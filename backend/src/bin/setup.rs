//! whiten-setup：首次部署向导。全部交互在终端完成，不打开浏览器。
//!
//! 子命令：`check` / `deps` / `prefetch` / `config` / `launch` / `all`。
//! 关键约束：API Key 只从隐藏输入读、不打印、不进命令行；写 `.env` 后收紧权限。

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use ureq::AgentBuilder;

type Res<T> = Result<T, String>;

#[derive(Parser)]
#[command(name = "whiten-setup", version, about = "人像精修后端部署向导")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 检查 Python 3.12 / Node >= 20 / cargo / 磁盘余量
    Check,
    /// 建 .venv 并装依赖（优先 uv，回退 venv）
    Deps,
    /// 下载并校验全部模型权重
    Prefetch {
        #[arg(long)]
        check: bool,
        #[arg(long)]
        include_ground: bool,
        #[arg(long)]
        only: Option<String>,
    },
    /// 交互向导，写入 .env
    Config,
    /// 确保服务健康后拉起 pi
    Launch,
    /// check -> deps -> prefetch -> config
    All,
}

#[derive(Clone, Copy)]
struct Provider {
    key: &'static str,
    name: &'static str,
    base: &'static str,
    model: &'static str,
    vision: bool,
}

const PROVIDERS: [Provider; 6] = [
    Provider {
        key: "deepseek",
        name: "DeepSeek",
        base: "https://api.deepseek.com/v1",
        model: "deepseek-chat",
        vision: false,
    },
    Provider {
        key: "qwen",
        name: "通义千问",
        base: "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: "qwen-plus",
        vision: false,
    },
    Provider {
        key: "doubao",
        name: "火山方舟豆包",
        base: "https://ark.cn-beijing.volces.com/api/v3",
        model: "doubao-1-5-pro-32k-250115",
        vision: false,
    },
    Provider {
        key: "openai",
        name: "OpenAI",
        base: "https://api.openai.com/v1",
        model: "gpt-4o-mini",
        vision: true,
    },
    Provider {
        key: "gemini",
        name: "Gemini",
        base: "https://generativelanguage.googleapis.com/v1beta/openai",
        model: "gemini-2.0-flash",
        vision: true,
    },
    Provider {
        key: "custom",
        name: "自定义 OpenAI 兼容",
        base: "http://127.0.0.1:11434/v1",
        model: "",
        vision: false,
    },
];

fn project_root() -> PathBuf {
    std::env::var("WHITEN_ROOT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn write_prompt(text: &str) {
    print!("{text}");
    let _ = std::io::stdout().flush();
}

fn read_line(prompt: &str) -> Res<String> {
    write_prompt(prompt);
    let mut line = String::new();
    let read = std::io::stdin()
        .read_line(&mut line)
        .map_err(|e| format!("读取输入失败：{e}"))?;
    if read == 0 {
        // 管道喂完或终端 Ctrl-D：继续按默认值会把向导卡成死循环。
        return Err("输入结束（EOF）".into());
    }
    Ok(line.trim().to_string())
}

fn read_default(prompt: &str, default: &str) -> Res<String> {
    let got = read_line(&format!("{prompt} [{default}]: "))?;
    Ok(if got.is_empty() { default.to_string() } else { got })
}

/// 隐藏输入：终端里不回显；被管道喂入（自动化）时退回普通读行。
fn read_secret(prompt: &str) -> Res<String> {
    write_prompt(&format!("{prompt}: "));
    if std::io::stdin().is_terminal() {
        let value = rpassword::read_password().map_err(|e| format!("读取 Key 失败：{e}"))?;
        Ok(value.trim().to_string())
    } else {
        let mut line = String::new();
        let read = std::io::stdin()
            .read_line(&mut line)
            .map_err(|e| format!("读取 Key 失败：{e}"))?;
        if read == 0 {
            return Err("输入结束（EOF）".into());
        }
        Ok(line.trim().to_string())
    }
}

fn yes_no(prompt: &str, default_yes: bool) -> Res<bool> {
    let hint = if default_yes { "Y/n" } else { "y/N" };
    loop {
        let got = read_line(&format!("{prompt} [{hint}]: "))?.to_ascii_lowercase();
        if got.is_empty() {
            return Ok(default_yes);
        }
        match got.as_str() {
            "y" | "yes" | "是" => return Ok(true),
            "n" | "no" | "否" => return Ok(false),
            _ => write_prompt("请输入 y 或 n："),
        }
    }
}

fn choose(prompt: &str, labels: &[&str], default: usize) -> Res<usize> {
    println!("{prompt}");
    for (index, label) in labels.iter().enumerate() {
        println!("  {}. {}", index + 1, label);
    }
    loop {
        let got = read_line(&format!("选择 [{}]: ", default + 1))?;
        if got.is_empty() {
            return Ok(default);
        }
        if let Ok(value) = got.parse::<usize>() {
            if (1..=labels.len()).contains(&value) {
                return Ok(value - 1);
            }
        }
        write_prompt("输入序号：");
    }
}

fn parse_env(text: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((key, value)) = line.split_once('=') {
            let value = value.trim().trim_matches('"').trim_matches('\'').to_string();
            map.insert(key.trim().to_string(), value);
        }
    }
    map
}

fn load_env(path: &Path) -> BTreeMap<String, String> {
    std::fs::read_to_string(path)
        .map(|text| parse_env(&text))
        .unwrap_or_default()
}

const MANAGED_KEYS: [&str; 9] = [
    "WHITEN_PORT",
    "WHITEN_BIND",
    "RESTORE_POLICY",
    "VLM_REVIEW",
    "WHITEN_FAST_WORKER",
    "WHITEN_TTL_POLL_SECONDS",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
];

fn render_env(values: &BTreeMap<String, String>) -> String {
    let mut out = String::from("# 由 whiten-setup config 生成；Key 只在本机\n");
    for key in MANAGED_KEYS {
        if let Some(value) = values.get(key) {
            out.push_str(&format!("{key}={value}\n"));
        }
    }
    for (key, value) in values {
        if !MANAGED_KEYS.contains(&key.as_str()) {
            out.push_str(&format!("{key}={value}\n"));
        }
    }
    out
}

fn secrets_perm(path: &Path) -> Res<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(path)
            .map_err(|e| format!("读取 {} 权限失败：{e}", path.display()))?
            .permissions();
        perms.set_mode(0o600);
        std::fs::set_permissions(path, perms)
            .map_err(|e| format!("设置 {} 权限失败：{e}", path.display()))?;
    }
    #[cfg(windows)]
    {
        let user = std::env::var("USERNAME").unwrap_or_else(|_| "current".into());
        let status = Command::new("icacls")
            .arg(path)
            .arg("/inheritance:r")
            .arg("/grant:r")
            .arg(format!("{user}:F"))
            .status()
            .map_err(|e| format!("icacls 执行失败：{e}"))?;
        if !status.success() {
            return Err("icacls 收紧 .env 权限失败".into());
        }
    }
    Ok(())
}

fn write_env(root: &Path, values: &BTreeMap<String, String>) -> Res<PathBuf> {
    let path = root.join(".env");
    let tmp = root.join(".env.tmp");
    std::fs::write(&tmp, render_env(values)).map_err(|e| format!("写 {} 失败：{e}", tmp.display()))?;
    secrets_perm(&tmp)?;
    // Windows 的 rename 不能覆盖已有文件；先删再改名，两平台行为一致。
    if path.exists() {
        std::fs::remove_file(&path).map_err(|e| format!("替换 {} 失败：{e}", path.display()))?;
    }
    std::fs::rename(&tmp, &path).map_err(|e| format!("落盘 {} 失败：{e}", path.display()))?;
    Ok(path)
}

fn mask_key(key: &str) -> String {
    let chars: Vec<char> = key.chars().collect();
    if chars.len() <= 4 {
        return "****".into();
    }
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("****{tail}")
}

fn print_summary(provider: &Provider, base: &str, model: &str, port: u16, vlm: bool, key: &str) {
    println!();
    println!("配置已写入 .env：");
    println!("  服务商   {}（{}）", provider.name, provider.key);
    println!("  Base URL {base}");
    println!("  模型     {model}");
    println!("  端口     {port}");
    println!("  VLM 自检 {}", if vlm { "开" } else { "关" });
    println!("  Key      {}", mask_key(key));
    println!();
    println!("下一步：whiten-setup launch（会拉起服务并启动 pi）");
}

enum ValidateError {
    Auth(String),
    NotFound(String),
    Timeout(String),
    Unreachable(String),
    Other(String),
}

impl ValidateError {
    fn reason(&self) -> &str {
        match self {
            Self::Auth(s)
            | Self::NotFound(s)
            | Self::Timeout(s)
            | Self::Unreachable(s)
            | Self::Other(s) => s,
        }
    }
}

fn classify_transport(message: &str) -> ValidateError {
    let lower = message.to_ascii_lowercase();
    if lower.contains("timed out") || lower.contains("timeout") {
        ValidateError::Timeout("请求超时；检查网络或代理".into())
    } else {
        ValidateError::Unreachable(format!("连不上服务：{message}"))
    }
}

fn validate_key(base: &str, key: &str, model: &str) -> Result<(), ValidateError> {
    let url = format!("{}/chat/completions", base.trim_end_matches('/'));
    let agent = AgentBuilder::new().timeout(Duration::from_secs(20)).build();
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
    });
    let response = agent
        .post(&url)
        .set("Authorization", &format!("Bearer {key}"))
        .set("Content-Type", "application/json")
        .send_json(body);

    match response {
        Ok(resp) => {
            let text = resp.into_string().unwrap_or_default();
            match serde_json::from_str::<Value>(&text) {
                Ok(value) if value.get("choices").is_some() => Ok(()),
                _ => Err(ValidateError::Other(format!(
                    "返回里没有 choices，可能不是 OpenAI 兼容接口：{}",
                    text.chars().take(160).collect::<String>()
                ))),
            }
        }
        Err(ureq::Error::Status(status, resp)) => {
            let text = resp.into_string().unwrap_or_default();
            let detail = text.chars().take(200).collect::<String>();
            match status {
                401 | 403 => Err(ValidateError::Auth(
                    "Key 无效或没有权限（HTTP 401/403）".into(),
                )),
                404 => Err(ValidateError::NotFound(
                    "Base URL 或模型名不对（HTTP 404）".into(),
                )),
                429 => Err(ValidateError::Other("被限流（HTTP 429），稍后再试".into())),
                other => Err(ValidateError::Other(format!(
                    "HTTP {other}：{detail}"
                ))),
            }
        }
        Err(ureq::Error::Transport(err)) => Err(classify_transport(&err.to_string())),
    }
}

fn list_models(base: &str, key: &str) -> Res<Vec<String>> {
    let url = format!("{}/models", base.trim_end_matches('/'));
    let agent = AgentBuilder::new().timeout(Duration::from_secs(15)).build();
    match agent
        .get(&url)
        .set("Authorization", &format!("Bearer {key}"))
        .call()
    {
        Ok(resp) => {
            let value: Value = resp
                .into_json()
                .map_err(|e| format!("模型列表不是 JSON：{e}"))?;
            let mut names: Vec<String> = value
                .get("data")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| item.get("id").and_then(Value::as_str))
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            names.sort();
            names.dedup();
            Ok(names)
        }
        Err(ureq::Error::Status(status, _)) => Err(format!("拉取模型列表失败：HTTP {status}")),
        Err(ureq::Error::Transport(err)) => Err(format!("拉取模型列表失败：{err}")),
    }
}

fn cmd_config(root: &Path) -> Res<()> {
    let env_path = root.join(".env");
    let mut existing = BTreeMap::new();
    if env_path.exists() {
        let choice = read_line(
            "发现已有 .env：[k] 保留不动  [r] 重新配置（备份为 .env.bak）  [q] 退出 [k]: ",
        )?
        .to_ascii_lowercase();
        match choice.as_str() {
            "" | "k" => {
                println!("保留现有 .env，未做修改。");
                return Ok(());
            }
            "q" => return Err("用户退出".into()),
            "r" => {
                existing = load_env(&env_path);
                std::fs::copy(&env_path, root.join(".env.bak"))
                    .map_err(|e| format!("备份 .env 失败：{e}"))?;
                println!("已备份为 .env.bak");
            }
            _ => return Err("无效选择".into()),
        }
    }

    let labels: Vec<&str> = PROVIDERS.iter().map(|p| p.name).collect();
    let default_provider = PROVIDERS
        .iter()
        .position(|p| existing.get("OPENAI_BASE_URL").map(|b| b == p.base).unwrap_or(false))
        .unwrap_or(0);
    let chosen = choose("选择服务商：", &labels, default_provider)?;
    let provider = PROVIDERS[chosen];

    let existing_base = existing.get("OPENAI_BASE_URL").cloned();
    let existing_model = existing.get("OPENAI_MODEL").cloned();
    let existing_key = existing.get("OPENAI_API_KEY").cloned();
    let existing_vlm = existing.get("VLM_REVIEW").map(|v| v != "off").unwrap_or(provider.vision);
    let existing_port = existing
        .get("WHITEN_PORT")
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(8765);

    let mut base = read_default(
        "Base URL",
        existing_base.as_deref().unwrap_or(provider.base),
    )?;
    if base.trim().is_empty() {
        return Err("Base URL 不能为空".into());
    }

    let mut key = String::new();
    if let Some(old) = &existing_key {
        if yes_no(&format!("沿用已有的 Key（{}）？", mask_key(old)), true)? {
            key = old.clone();
        }
    }
    if key.is_empty() {
        key = read_secret("API Key（输入不回显）")?;
        if key.is_empty() {
            return Err("API Key 不能为空".into());
        }
    }

    let mut model = read_default(
        "模型名",
        existing_model.as_deref().unwrap_or(provider.model),
    )?;
    if model.is_empty() {
        return Err("模型名不能为空".into());
    }

    if yes_no("尝试拉取 /models 列表？", false)? {
        match list_models(&base, &key) {
            Ok(names) if !names.is_empty() => {
                for (index, name) in names.iter().take(20).enumerate() {
                    println!("  {}. {}", index + 1, name);
                }
                let picked = read_line("输入序号或直接敲模型名（回车沿用当前）：")?;
                if let Ok(index) = picked.parse::<usize>() {
                    if (1..=names.len()).contains(&index) {
                        model = names[index - 1].clone();
                    }
                } else if !picked.is_empty() {
                    model = picked;
                }
            }
            Ok(_) => println!("模型列表为空，改用手填。"),
            Err(err) => println!("{err}；改用手填。"),
        }
    }

    let mut vlm = yes_no("启用 VLM 自检（让模型看局部裁片）？", existing_vlm)?;
    if vlm && !provider.vision {
        println!(
            "⚠ 当前服务商默认模型 {} 可能不支持看图；VLM 自检调用会失败，但不会影响主链路。",
            model
        );
        vlm = yes_no("仍然启用？", false)?;
    }

    let port_text = read_default("服务端口", &existing_port.to_string())?;
    let mut port = port_text
        .parse::<u16>()
        .ok()
        .filter(|p| *p > 0)
        .ok_or_else(|| "端口必须是 1..65535 的整数".to_string())?;

    // 实测校验；失败时可重试 / 改 Key / 改 Base URL 与模型。
    loop {
        print!("正在校验 Key 与连通性…… ");
        let _ = std::io::stdout().flush();
        match validate_key(&base, &key, &model) {
            Ok(()) => {
                println!("通过");
                break;
            }
            Err(err) => {
                println!("失败");
                println!("原因：{}", err.reason());
                let choice = read_line(
                    "  [r] 重试  [k] 修改 Key  [b] 修改 Base URL/模型  [q] 退出 [r]: ",
                )?
                .to_ascii_lowercase();
                match choice.as_str() {
                    "" | "r" => continue,
                    "k" => {
                        key = read_secret("API Key（输入不回显）")?;
                        if key.is_empty() {
                            return Err("API Key 不能为空".into());
                        }
                    }
                    "b" => {
                        base = read_default("Base URL", &base)?;
                        model = read_default("模型名", &model)?;
                        if let Ok(value) = read_line(&format!("服务端口 [{port}]: "))?.parse::<u16>() {
                            if value > 0 {
                                port = value;
                            }
                        }
                    }
                    "q" => return Err("用户放弃，未写入 .env".into()),
                    _ => println!("无效选择，按重试处理。"),
                }
            }
        }
    }

    let mut values = existing.clone();
    values.insert("WHITEN_PORT".into(), port.to_string());
    values.insert("WHITEN_BIND".into(), "127.0.0.1".into());
    values
        .entry("RESTORE_POLICY".into())
        .or_insert_with(|| "agent".into());
    values.insert("VLM_REVIEW".into(), if vlm { "on".into() } else { "off".into() });
    values
        .entry("WHITEN_FAST_WORKER".into())
        .or_insert_with(|| "on".into());
    values
        .entry("WHITEN_TTL_POLL_SECONDS".into())
        .or_insert_with(|| "60".into());
    values.insert("OPENAI_BASE_URL".into(), base.clone());
    values.insert("OPENAI_API_KEY".into(), key.clone());
    values.insert("OPENAI_MODEL".into(), model.clone());

    let path = write_env(root, &values)?;
    println!("已写入 {}（权限已收紧）", path.display());
    print_summary(&provider, &base, &model, port, vlm, &key);
    Ok(())
}

fn version_of(program: &str) -> Option<String> {
    let output = Command::new(program).arg("--version").output().ok()?;
    let mut text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        text = String::from_utf8_lossy(&output.stderr).trim().to_string();
    }
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn venv_python(root: &Path) -> Option<PathBuf> {
    let candidates = if cfg!(windows) {
        vec![root.join(".venv").join("Scripts").join("python.exe")]
    } else {
        vec![root.join(".venv").join("bin").join("python")]
    };
    candidates.into_iter().find(|p| p.is_file())
}

fn system_python() -> Option<(String, String)> {
    for program in ["python3.12", "python3", "python"] {
        if let Some(version) = version_of(program) {
            if version.to_ascii_lowercase().contains("python 3.1") {
                return Some((program.to_string(), version));
            }
            return Some((program.to_string(), version));
        }
    }
    None
}

fn find_cargo() -> Option<String> {
    if version_of("cargo").is_some() {
        return Some("cargo".into());
    }
    if let Ok(cargo_home) = std::env::var("CARGO_HOME") {
        let exe = Path::new(&cargo_home)
            .join("bin")
            .join(if cfg!(windows) { "cargo.exe" } else { "cargo" });
        if exe.is_file() {
            return Some(exe.display().to_string());
        }
    }
    None
}

/// Pi 的要求是 Node >= 22.19；只看大版本会把 22.0–22.18 放过去。
fn node_supports_pi(version: &str) -> bool {
    let mut parts = version.trim().trim_start_matches('v').split('.');
    let major: u32 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    let minor: u32 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    major > 22 || (major == 22 && minor >= 19)
}

fn human_gb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn cmd_check(root: &Path) -> Res<()> {
    println!("检查项目：{}", root.display());
    let mut failures = 0;

    let python = venv_python(root)
        .and_then(|p| version_of(&p.display().to_string()))
        .or_else(|| system_python().map(|(_, v)| v));
    match &python {
        Some(version) if version.contains("3.12") => println!("  ✅ {version}"),
        Some(version) => {
            println!("  ❌ {version}（需要 3.12）");
            println!("     安装：https://www.python.org/downloads/ 或 whiten-setup deps");
            failures += 1;
        }
        None => {
            println!("  ❌ 找不到 Python 3.12");
            println!("     安装：https://www.python.org/downloads/");
            failures += 1;
        }
    }

    let node_program = local_node(root)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "node".into());
    match version_of(&node_program) {
        Some(version) => {
            if node_supports_pi(&version) {
                println!("  ✅ Node {version}");
            } else {
                println!("  ❌ Node {version}（需要 >= 22.19，Pi 运行需要）");
                println!("     升级：https://nodejs.org/en/download");
                failures += 1;
            }
        }
        None => {
            println!("  ❌ 找不到 Node（需要 >= 22.19，Pi 运行需要）");
            println!("     安装：https://nodejs.org/en/download");
            failures += 1;
        }
    }

    match find_cargo() {
        Some(_) => println!("  ✅ cargo"),
        None => {
            println!("  ❌ 找不到 cargo");
            println!("     安装：https://rustup.rs");
            failures += 1;
        }
    }

    match fs2::available_space(root) {
        Ok(free) => {
            let gb = human_gb(free);
            if gb >= 4.0 {
                println!("  ✅ 磁盘余量 {gb:.1}GB");
                if gb < 8.0 {
                    println!("     提示：模型全部下载约需 1GB，建议留 8GB 以上");
                }
            } else {
                println!("  ❌ 磁盘余量 {gb:.1}GB（至少 4GB）");
                failures += 1;
            }
        }
        Err(err) => println!("  ⚠ 读不到磁盘余量：{err}"),
    }

    if failures > 0 {
        Err(format!("{failures} 项检查未通过"))
    } else {
        println!("检查通过。");
        Ok(())
    }
}

fn run_status(mut command: Command) -> Res<bool> {
    let status = command
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| format!("执行失败：{e}"))?;
    Ok(status.success())
}

fn run_command(command: Command) -> Res<()> {
    if run_status(command)? {
        Ok(())
    } else {
        Err("命令没有成功退出".into())
    }
}

fn cmd_deps(root: &Path) -> Res<()> {
    let requirements = root.join("worker").join("requirements.txt");
    if !requirements.is_file() {
        return Err(format!("找不到 {}", requirements.display()));
    }
    let has_uv = version_of("uv").is_some();
    let python = venv_python(root);

    if python.is_none() {
        println!("创建 .venv……");
        if has_uv {
            let mut command = Command::new("uv");
            command
                .current_dir(root)
                .env("UV_CACHE_DIR", root.join(".uv-cache"))
                .args(["venv", ".venv", "--python", "3.12"]);
            run_command(command).or_else(|_| {
                println!("uv 失败，回退 python -m venv");
                let (program, _) = system_python().ok_or_else(|| "找不到 Python".to_string())?;
                let mut command = Command::new(program);
                command.current_dir(root).args(["-m", "venv", ".venv"]);
                run_command(command)
            })?;
        } else {
            let (program, _) = system_python().ok_or_else(|| "找不到 Python 3.12".to_string())?;
            let mut command = Command::new(program);
            command.current_dir(root).args(["-m", "venv", ".venv"]);
            run_command(command)?;
        }
    }
    let python = venv_python(root).ok_or_else(|| "创建 .venv 后仍找不到 python".to_string())?;
    if let Ok(mirror) = std::env::var("PIP_INDEX_URL") {
        if !mirror.trim().is_empty() {
            println!("使用 pip 镜像：{mirror}");
        }
    }
    println!("安装依赖：{}", requirements.display());
    let mut installed = false;
    if has_uv {
        let mut command = Command::new("uv");
        command
            .current_dir(root)
            .env("UV_CACHE_DIR", root.join(".uv-cache"))
            .arg("pip")
            .arg("install")
            .arg("--python")
            .arg(&python)
            .arg("-r")
            .arg(&requirements);
        if run_status(command)? {
            installed = true;
        } else {
            println!("uv 安装失败，回退到 pip。");
        }
    }
    if !installed {
        let mut command = Command::new(&python);
        command
            .current_dir(root)
            .env("PIP_NO_CACHE_DIR", "1")
            .args(["-m", "pip", "install", "-r"])
            .arg(&requirements);
        run_command(command)?;
    }
    println!("依赖安装完成。");
    Ok(())
}

fn cmd_prefetch(root: &Path, check: bool, include_ground: bool, only: Option<&str>) -> Res<()> {
    let python = venv_python(root)
        .ok_or_else(|| "还没有 .venv，先跑 whiten-setup deps".to_string())?;
    let worker_dir = root.join("worker");
    if !worker_dir.is_dir() {
        return Err(format!("找不到 {}", worker_dir.display()));
    }
    let mut command = Command::new(&python);
    command
        .current_dir(&worker_dir)
        .args(["-m", "whiten_worker.prefetch", "--root"])
        .arg(root);
    if check {
        command.arg("--check");
    }
    if include_ground {
        command.arg("--include-ground");
    }
    if let Some(only) = only {
        command.arg("--only").arg(only);
    }
    command
        .env("PYTHONUNBUFFERED", "1")
        .env("HF_HOME", root.join("models").join("hf"))
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("MODELSCOPE_CACHE", root.join("models").join("modelscope"));
    run_command(command)
}

fn health_state(port: u16) -> Option<String> {
    let url = format!("http://127.0.0.1:{port}/health");
    let agent = AgentBuilder::new().timeout(Duration::from_secs(2)).build();
    let response = agent.get(&url).call().ok()?;
    let value: Value = response.into_json().ok()?;
    value
        .get("state")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// 项目内自带的 Node：`whiten-setup` 用 `npm install --prefix .pi-runtime/pi`
/// 装 Pi 时也把 Node 放在 `.pi-runtime/node`，不依赖系统 PATH。
fn local_node(root: &Path) -> Option<PathBuf> {
    let base = root.join(".pi-runtime").join("node");
    let candidates = if cfg!(windows) {
        vec![base.join("node.exe")]
    } else {
        vec![base.join("bin").join("node")]
    };
    candidates.into_iter().find(|p| p.is_file())
}

/// Pi 的查找顺序：`PI_BIN` > 项目内 `.pi-runtime/pi/bin/pi` > PATH。
/// 项目内优先，保证用的是这个仓库固定的版本，而不是系统里碰巧装的那份。
fn find_pi(root: &Path) -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("PI_BIN") {
        let p = PathBuf::from(raw.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let local = root.join(".pi-runtime").join("pi").join("bin");
    let candidates = if cfg!(windows) {
        vec![local.join("pi.cmd"), local.join("pi.exe")]
    } else {
        vec![local.join("pi")]
    };
    if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
        return Some(found);
    }
    let program = if cfg!(windows) { "pi.cmd" } else { "pi" };
    if version_of(program).is_some() {
        return Some(PathBuf::from(program));
    }
    None
}

/// 用项目内 Pi 时补两件事：npm 的 `pi` 是 `#!/usr/bin/env node`，要把自带 Node
/// 放到 PATH 前面；默认 agent 目录在只读的 `~/.pi/agent`，改到项目内。
fn pi_env(root: &Path, pi: &Path) -> Vec<(String, String)> {
    let runtime = root.join(".pi-runtime");
    let mut env = Vec::new();
    if !pi.starts_with(&runtime) {
        return env;
    }
    if let Some(node) = local_node(root) {
        let bin_dir = node.parent().unwrap_or(root).display().to_string();
        let old = std::env::var("PATH").unwrap_or_default();
        let sep = if cfg!(windows) { ";" } else { ":" };
        env.push(("PATH".into(), format!("{bin_dir}{sep}{old}")));
    }
    if std::env::var_os("PI_CODING_AGENT_DIR").is_none() {
        let agent = runtime.join("agent");
        let _ = std::fs::create_dir_all(&agent);
        env.push(("PI_CODING_AGENT_DIR".into(), agent.display().to_string()));
    }
    env
}

fn find_server(root: &Path) -> Option<PathBuf> {
    let name = if cfg!(windows) {
        "whiten-server.exe"
    } else {
        "whiten-server"
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join(name);
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    for profile in ["debug", "release"] {
        let candidate = root.join("target").join(profile).join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn spawn_server(root: &Path, env_values: &BTreeMap<String, String>) -> Res<()> {
    let mut command = if let Some(server) = find_server(root) {
        Command::new(server)
    } else if find_cargo().is_some() {
        let mut command = Command::new(find_cargo().unwrap());
        command.args(["run", "--quiet", "--bin", "whiten-server"]);
        command
    } else {
        return Err("找不到 whiten-server，也找不到 cargo；请先 cargo build".into());
    };
    // 服务日志落到 sessions/server.log：不能让子进程继承 setup 的 stdout，
    // 否则调用方用管道接 setup 输出时，管道会一直被服务进程占住。
    let log_dir = root.join("sessions");
    std::fs::create_dir_all(&log_dir).map_err(|e| format!("创建 {} 失败：{e}", log_dir.display()))?;
    let log_path = log_dir.join("server.log");
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| format!("打开日志 {} 失败：{e}", log_path.display()))?;
    let log_err = log
        .try_clone()
        .map_err(|e| format!("复制日志句柄失败：{e}"))?;
    command
        .current_dir(root)
        .env("WHITEN_ROOT", root)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err));
    for (key, value) in env_values {
        command.env(key, value);
    }
    command
        .spawn()
        .map_err(|e| format!("拉起 whiten-server 失败：{e}"))?;
    println!(
        "已拉起 whiten-server（日志 {}），等待就绪……",
        log_path.display()
    );
    Ok(())
}

fn cmd_launch(root: &Path) -> Res<()> {
    let env_path = root.join(".env");
    if !env_path.is_file() {
        return Err("还没有 .env，先跑 whiten-setup config".into());
    }
    let env_values = load_env(&env_path);
    let port = env_values
        .get("WHITEN_PORT")
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(8765);

    // 首次启动先把三个大权重下下来：prefetch 有进度、有续传、有 SHA-256。
    // 失败不拦启动——服务起来后 /restore 会给出 README 的手动步骤。
    let auto_off = std::env::var("WHITEN_AUTO_PREFETCH")
        .ok()
        .or_else(|| env_values.get("WHITEN_AUTO_PREFETCH").cloned())
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "false" | "0" | "no"))
        .unwrap_or(false);
    if auto_off {
        println!("WHITEN_AUTO_PREFETCH=off，跳过权重预下载");
    } else {
        println!("检查外部权重（GPEN / MUSIQ / joint，缺了会自动下载）……");
        if let Err(message) = cmd_prefetch(root, false, false, Some("gpen,musiq,joint")) {
            println!("自动下载未全部成功：{message}");
            println!("服务继续启动；/restore 会提示 README「手动下载的权重」里的手动步骤。");
        }
    }

    let mut state = health_state(port);
    if state.as_deref() != Some("ready") {
        spawn_server(root, &env_values)?;
        let started = Instant::now();
        loop {
            std::thread::sleep(Duration::from_secs(1));
            state = health_state(port);
            if state.as_deref() == Some("ready") {
                break;
            }
            if started.elapsed() > Duration::from_secs(180) {
                return Err(format!(
                    "whiten-server 180s 内未就绪（最后状态：{}）",
                    state.unwrap_or_else(|| "无响应".into())
                ));
            }
            if started.elapsed().as_secs() % 10 == 0 {
                println!("  等待中（{}s）……", started.elapsed().as_secs());
            }
        }
    }
    println!("服务已就绪：http://127.0.0.1:{port}");

    let pi = find_pi(root).ok_or_else(|| {
        "找不到 pi 命令。先装 Node 22.19+，再执行 \
         npm install -g --ignore-scripts --prefix .pi-runtime/pi @earendil-works/pi-coding-agent；\
         或用 PI_BIN 指定已有 pi"
            .to_string()
    })?;
    println!(
        "启动 pi（{}，工作目录 {}）……",
        pi.display(),
        root.display()
    );
    let mut command = Command::new(&pi);
    command
        .current_dir(root)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .env("WHITEN_SERVER", format!("http://127.0.0.1:{port}"));
    for (key, value) in pi_env(root, &pi) {
        command.env(key, value);
    }
    for (key, value) in &env_values {
        command.env(key, value);
    }
    let status = command
        .status()
        .map_err(|e| format!("启动 pi 失败：{e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("pi 退出码 {:?}", status.code()))
    }
}

fn cmd_all(root: &Path) -> Res<()> {
    cmd_check(root)?;
    cmd_deps(root)?;
    cmd_prefetch(root, false, false, None)?;
    cmd_config(root)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let root = project_root();
    let result = match cli.cmd {
        Cmd::Check => cmd_check(&root),
        Cmd::Deps => cmd_deps(&root),
        Cmd::Prefetch {
            check,
            include_ground,
            only,
        } => cmd_prefetch(&root, check, include_ground, only.as_deref()),
        Cmd::Config => cmd_config(&root),
        Cmd::Launch => cmd_launch(&root),
        Cmd::All => cmd_all(&root),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("错误：{message}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_roundtrip_keeps_unknown_keys_and_managed_order() {
        let mut values = BTreeMap::new();
        values.insert("OPENAI_API_KEY".into(), "sk-test".into());
        values.insert("WHITEN_PORT".into(), "9000".into());
        values.insert("CUSTOM_FLAG".into(), "1".into());
        let text = render_env(&values);
        assert!(text.contains("WHITEN_PORT=9000"));
        assert!(text.contains("OPENAI_API_KEY=sk-test"));
        assert!(text.contains("CUSTOM_FLAG=1"));
        let parsed = parse_env(&text);
        assert_eq!(parsed.get("OPENAI_API_KEY").unwrap(), "sk-test");
        assert_eq!(parsed.get("CUSTOM_FLAG").unwrap(), "1");
    }

    #[test]
    fn mask_key_only_shows_tail() {
        assert_eq!(mask_key("sk-1234567890"), "****7890");
        assert_eq!(mask_key("abc"), "****");
    }

    #[test]
    fn provider_defaults_are_openai_compatible() {
        for provider in PROVIDERS {
            assert!(!provider.base.is_empty());
            assert!(provider.base.starts_with("http"));
        }
        assert_eq!(PROVIDERS[0].key, "deepseek");
    }

    #[test]
    fn finds_project_local_pi() {
        let dir = tempfile::tempdir().unwrap();
        let pi = dir
            .path()
            .join(".pi-runtime")
            .join("pi")
            .join("bin")
            .join(if cfg!(windows) { "pi.cmd" } else { "pi" });
        std::fs::create_dir_all(pi.parent().unwrap()).unwrap();
        std::fs::write(&pi, b"stub").unwrap();
        assert_eq!(find_pi(dir.path()).as_deref(), Some(pi.as_path()));
    }

    #[test]
    fn local_pi_gets_node_path_and_agent_dir() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = dir.path().join(".pi-runtime");
        let node = if cfg!(windows) {
            runtime.join("node").join("node.exe")
        } else {
            runtime.join("node").join("bin").join("node")
        };
        std::fs::create_dir_all(node.parent().unwrap()).unwrap();
        std::fs::write(&node, b"stub").unwrap();
        let pi = runtime.join("pi").join("bin").join("pi");
        std::fs::create_dir_all(pi.parent().unwrap()).unwrap();
        std::fs::write(&pi, b"stub").unwrap();
        let env = pi_env(dir.path(), &pi);
        assert!(env.iter().any(|(k, _)| k == "PATH"));
        assert!(env.iter().any(|(k, v)| {
            k == "PI_CODING_AGENT_DIR" && v.ends_with("agent")
        }));
    }

    #[test]
    fn node_threshold_is_22_19() {
        assert!(node_supports_pi("v26.13.1"));
        assert!(node_supports_pi("v22.19.0"));
        assert!(node_supports_pi("v23.0.0"));
        assert!(!node_supports_pi("v22.18.9"));
        assert!(!node_supports_pi("v18.19.1"));
        assert!(!node_supports_pi("garbage"));
    }

    #[test]
    fn transport_errors_are_classified() {
        assert!(matches!(
            classify_transport("Connection timed out"),
            ValidateError::Timeout(_)
        ));
        assert!(matches!(
            classify_transport("Connection refused"),
            ValidateError::Unreachable(_)
        ));
    }
}
