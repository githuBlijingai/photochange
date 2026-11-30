//! 项目内 Node + Pi 运行时：下载、安装、查找与启动环境。
//!
//! 约束（用户明确要求）：
//!
//! - Node 26 与 Pi 只装在项目 `.pi-runtime/` 下，**不碰系统 Node**，也不改系统 PATH；
//! - 安装由项目自己完成：`whiten-setup pi`，首次 `whiten-setup launch` 缺了也会自动补；
//! - 已有系统 Node 18 不受影响，`pi` 子进程只在启动时临时前置 `.pi-runtime/node/bin`。
//!
//! 目录结构：
//!
//! ```text
//! .pi-runtime/
//!   node/    官方 Node 26（解压后整目录，name 里的平台后缀已去掉）
//!   pi/      npm --prefix，bin/pi + node_modules/@earendil-works/pi-coding-agent
//!   agent/   PI_CODING_AGENT_DIR（家目录只读时默认的 ~/.pi/agent 建不出来）
//!   .npm-cache  项目内 npm 缓存（~/.npm 可能不可写）
//! ```

use std::env;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};

/// 与 docs/17 的安装记录一致；升级时改这里，旧目录会被整体替换。
pub const NODE_VERSION: &str = "26.13.1";
pub const PI_PACKAGE: &str = "@earendil-works/pi-coding-agent";
pub const DEFAULT_MIRROR: &str = "https://nodejs.org/dist";

pub fn runtime_dir(root: &Path) -> PathBuf {
    root.join(".pi-runtime")
}

pub fn pi_prefix(root: &Path) -> PathBuf {
    runtime_dir(root).join("pi")
}

pub fn agent_dir(root: &Path) -> PathBuf {
    runtime_dir(root).join("agent")
}

/// 项目内 Node 的可执行文件；没有就是 None。
pub fn local_node(root: &Path) -> Option<PathBuf> {
    let base = runtime_dir(root).join("node");
    let candidates = if cfg!(windows) {
        vec![base.join("node.exe")]
    } else {
        vec![base.join("bin").join("node")]
    };
    candidates.into_iter().find(|p| p.is_file())
}

fn local_pi(root: &Path) -> Option<PathBuf> {
    let base = pi_prefix(root).join("bin");
    let candidates = if cfg!(windows) {
        vec![base.join("pi.cmd"), base.join("pi.exe")]
    } else {
        vec![base.join("pi")]
    };
    candidates.into_iter().find(|p| p.is_file())
}

/// 查找顺序：`PI_BIN` > 项目内 `.pi-runtime/pi/bin/pi` > PATH。
/// 项目内优先，保证用的是仓库固定版本，不与用户全局安装的 pi 混用。
pub fn find_pi(root: &Path) -> Option<PathBuf> {
    if let Ok(raw) = env::var("PI_BIN") {
        let p = PathBuf::from(raw.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(found) = local_pi(root) {
        return Some(found);
    }
    let program = if cfg!(windows) { "pi.cmd" } else { "pi" };
    if version_of(Path::new(program)).is_some() {
        return Some(PathBuf::from(program));
    }
    None
}

/// 用项目内 Pi 时补两件事：npm 的 `pi` 是 `#!/usr/bin/env node`，要把自带 Node
/// 放到 PATH 前面；默认 agent 目录在只读的 `~/.pi/agent`，改到项目内。
pub fn pi_env(root: &Path, pi: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if !pi.starts_with(runtime_dir(root)) {
        return out;
    }
    if let Some(node) = local_node(root) {
        if let Some(bin_dir) = node.parent() {
            let old = env::var("PATH").unwrap_or_default();
            let sep = if cfg!(windows) { ";" } else { ":" };
            out.push((
                "PATH".into(),
                format!("{}{sep}{old}", bin_dir.display()),
            ));
        }
    }
    if env::var_os("PI_CODING_AGENT_DIR").is_none() {
        let agent = agent_dir(root);
        let _ = fs::create_dir_all(&agent);
        out.push((
            "PI_CODING_AGENT_DIR".into(),
            agent.display().to_string(),
        ));
    }
    out
}

/// Windows 的 npm 入口是 `.cmd`，CreateProcess 不能直接执行，需要 `cmd /C`。
pub fn command(program: &Path) -> Command {
    #[cfg(windows)]
    {
        let ext = program
            .extension()
            .and_then(|v| v.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if ext == "cmd" || ext == "bat" {
            let mut cmd = Command::new("cmd");
            cmd.arg("/C").arg(program);
            return cmd;
        }
    }
    Command::new(program)
}

fn version_of(program: &Path) -> Option<String> {
    let output = command(program).arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// 项目内 Pi 的版本；没装或跑不起来返回 None。
pub fn pi_version(root: &Path) -> Option<String> {
    let pi = local_pi(root)?;
    let mut command = command(&pi);
    command.arg("--version");
    for (key, value) in pi_env(root, &pi) {
        command.env(key, value);
    }
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// 确保 `.pi-runtime` 里的 Node 与 Pi 就绪；返回 Pi 版本。
///
/// 幂等：已经就绪时只做一次版本探测，不重复下载。
pub fn ensure(root: &Path) -> Result<String, String> {
    let want = format!("v{NODE_VERSION}");
    let node_ok = local_node(root)
        .and_then(|node| version_of(&node))
        .map(|v| v.trim() == want)
        .unwrap_or(false);
    if node_ok {
        println!("Node {want} 已就绪（{}）", runtime_dir(root).join("node").display());
    } else {
        install_node(root)?;
    }

    if pi_version(root).is_none() {
        install_pi(root)?;
    }
    let version = pi_version(root)
        .ok_or_else(|| "Pi 安装后仍无法运行，检查 .pi-runtime/pi/bin/pi".to_string())?;
    println!(
        "Pi {version} 已就绪（{}）",
        find_pi(root)
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "?".into())
    );
    Ok(version)
}

fn mirror() -> String {
    env::var("NODE_MIRROR")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_MIRROR.to_string())
        .trim_end_matches('/')
        .to_string()
}

/// 平台 → Node 官方分发包的后缀。独立成纯函数，Windows 分支在 Linux 上也能测。
fn platform_dist(os: &str, arch: &str) -> Option<(&'static str, &'static str)> {
    match (os, arch) {
        ("linux", "x86_64") => Some(("linux-x64", "tar.gz")),
        ("linux", "aarch64") => Some(("linux-arm64", "tar.gz")),
        ("macos", "x86_64") => Some(("darwin-x64", "tar.gz")),
        ("macos", "aarch64") => Some(("darwin-arm64", "tar.gz")),
        ("windows", "x86_64") => Some(("win-x64", "zip")),
        _ => None,
    }
}

fn current_dist() -> Result<(&'static str, &'static str), String> {
    platform_dist(env::consts::OS, env::consts::ARCH).ok_or_else(|| {
        format!(
            "不支持的平台：{} {}（Node 官方没有对应包）",
            env::consts::OS,
            env::consts::ARCH
        )
    })
}

fn install_node(root: &Path) -> Result<(), String> {
    let (dist, ext) = current_dist()?;
    let runtime = runtime_dir(root);
    let tmp = runtime.join(".tmp");
    if tmp.exists() {
        fs::remove_dir_all(&tmp).map_err(|e| format!("清理 {} 失败：{e}", tmp.display()))?;
    }
    fs::create_dir_all(&tmp).map_err(|e| format!("创建 {} 失败：{e}", tmp.display()))?;

    let name = format!("node-v{NODE_VERSION}-{dist}");
    let url = format!("{}/v{NODE_VERSION}/{name}.{ext}", mirror());
    let archive = tmp.join(format!("{name}.{ext}"));
    println!("下载 Node {NODE_VERSION}（{dist}，约 63MB）……");
    download(&url, &archive)?;

    // 官方 SHASUMS256.txt：镜像也带这份，校验通过才解压。
    let sums = tmp.join("SHASUMS256.txt");
    println!("校验 SHA-256……");
    download(&format!("{}/v{NODE_VERSION}/SHASUMS256.txt", mirror()), &sums)?;
    verify_checksum(&archive, &sums, &format!("{name}.{ext}"))?;

    println!("解压 Node……");
    let extract = tmp.join("extract");
    fs::create_dir_all(&extract).map_err(|e| format!("创建 {} 失败：{e}", extract.display()))?;
    extract_archive(&archive, &extract)?;
    let unpacked = extract.join(&name);
    if !unpacked.is_dir() {
        return Err(format!("解压后找不到 {}", unpacked.display()));
    }

    let target = runtime.join("node");
    if target.exists() {
        fs::remove_dir_all(&target)
            .map_err(|e| format!("替换旧 Node 失败（{}）：{e}", target.display()))?;
    }
    fs::rename(&unpacked, &target)
        .map_err(|e| format!("移动 {} 失败：{e}", target.display()))?;

    let node = local_node(root).ok_or_else(|| "Node 解压后找不到可执行文件".to_string())?;
    let version = version_of(&node).ok_or_else(|| "Node 解压后无法运行".to_string())?;
    println!("Node {version} 已装到 {}", target.display());
    let _ = fs::remove_dir_all(&tmp);
    Ok(())
}

fn install_pi(root: &Path) -> Result<(), String> {
    let node = local_node(root).ok_or_else(|| "还没装 Node，不能安装 Pi".to_string())?;
    let npm_cli = if cfg!(windows) {
        node.parent()
            .map(|p| p.join("node_modules").join("npm").join("bin").join("npm-cli.js"))
    } else {
        node.parent().map(|p| {
            p.join("..")
                .join("lib")
                .join("node_modules")
                .join("npm")
                .join("bin")
                .join("npm-cli.js")
        })
    }
    .ok_or_else(|| "定位 npm 失败".to_string())?;
    if !npm_cli.is_file() {
        return Err(format!("找不到 npm：{}", npm_cli.display()));
    }

    let prefix = pi_prefix(root);
    fs::create_dir_all(&prefix).map_err(|e| format!("创建 {} 失败：{e}", prefix.display()))?;
    println!("安装 Pi（{PI_PACKAGE}，npm）……");

    let mut command = Command::new(&node);
    command
        .arg(&npm_cli)
        .args([
            "install",
            "-g",
            "--ignore-scripts",
            "--no-audit",
            "--no-fund",
            "--prefix",
        ])
        .arg(&prefix)
        .arg(PI_PACKAGE)
        .env("npm_config_cache", runtime_dir(root).join(".npm-cache"))
        .stdin(std::process::Stdio::null());
    if let Some(bin_dir) = node.parent() {
        let old = env::var("PATH").unwrap_or_default();
        let sep = if cfg!(windows) { ";" } else { ":" };
        command.env("PATH", format!("{}{sep}{old}", bin_dir.display()));
    }
    if let Ok(registry) = env::var("PI_NPM_REGISTRY") {
        if !registry.trim().is_empty() {
            command.arg("--registry").arg(registry.trim());
        }
    }
    let status = command
        .status()
        .map_err(|e| format!("启动 npm 失败：{e}"))?;
    if !status.success() {
        return Err(format!(
            "npm 安装 Pi 失败（退出码 {:?}）；可设 PI_NPM_REGISTRY 换镜像后重试",
            status.code()
        ));
    }
    Ok(())
}

fn download(url: &str, dest: &Path) -> Result<(), String> {
    match download_ureq(url, dest) {
        Ok(()) => Ok(()),
        Err(first) => {
            // 某些网络对 rustls 的握手不友好（nodejs.org 实测会断），退回系统 curl。
            eprintln!("内置下载失败（{first}），改用 curl 重试……");
            download_curl(url, dest).map_err(|second| {
                format!(
                    "{first}；curl 也失败：{second}。可设 NODE_MIRROR（如 https://npmmirror.com/mirrors/node）后重试"
                )
            })
        }
    }
}

fn download_curl(url: &str, dest: &Path) -> Result<(), String> {
    let status = Command::new("curl")
        .args(["-L", "--fail", "--silent", "--show-error", "--output"])
        .arg(dest)
        .arg(url)
        .status()
        .map_err(|e| format!("找不到 curl：{e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("curl 退出码 {:?}", status.code()))
    }
}

fn download_ureq(url: &str, dest: &Path) -> Result<(), String> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(120))
        .build();
    let response = agent
        .get(url)
        .call()
        .map_err(|e| format!("下载失败 {url}：{e}"))?;
    let total = response
        .header("Content-Length")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let mut reader = response.into_reader();
    let mut file = File::create(dest).map_err(|e| format!("创建 {} 失败：{e}", dest.display()))?;
    let mut buffer = vec![0u8; 128 * 1024];
    let mut done = 0u64;
    let mut next_report = 10u64;
    loop {
        let n = reader
            .read(&mut buffer)
            .map_err(|e| format!("读取下载流失败：{e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buffer[..n])
            .map_err(|e| format!("写 {} 失败：{e}", dest.display()))?;
        done += n as u64;
        if total > 0 {
            let percent = done * 100 / total;
            if percent >= next_report {
                println!(
                    "  {:.1}MB / {:.1}MB（{percent}%）",
                    done as f64 / 1_048_576.0,
                    total as f64 / 1_048_576.0
                );
                while next_report <= percent {
                    next_report += 10;
                }
            }
        }
    }
    file.flush().map_err(|e| format!("写 {} 失败：{e}", dest.display()))?;
    if total > 0 && done != total {
        return Err(format!("下载不完整：{done} / {total} 字节"));
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("打开 {} 失败：{e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let n = file
            .read(&mut buffer)
            .map_err(|e| format!("读 {} 失败：{e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn verify_checksum(archive: &Path, sums: &Path, filename: &str) -> Result<(), String> {
    let text = fs::read_to_string(sums)
        .map_err(|e| format!("读 {} 失败：{e}", sums.display()))?;
    let expected = text
        .lines()
        .find_map(|line| {
            let mut parts = line.split_whitespace();
            let hash = parts.next()?;
            let name = parts.next()?;
            (name == filename || name == format!("*{filename}")).then(|| hash.to_string())
        })
        .ok_or_else(|| format!("{} 里找不到 {filename}", sums.display()))?;
    let got = sha256_file(archive)?;
    if got.eq_ignore_ascii_case(&expected) {
        Ok(())
    } else {
        Err(format!("SHA-256 不符：{got}（期望 {expected}）"))
    }
}

fn extract_archive(archive: &Path, dest: &Path) -> Result<(), String> {
    let name = archive
        .file_name()
        .and_then(|v| v.to_str())
        .unwrap_or_default();
    if name.ends_with(".zip") {
        extract_zip(archive, dest)
    } else {
        extract_tar_gz(archive, dest)
    }
}

fn extract_tar_gz(archive: &Path, dest: &Path) -> Result<(), String> {
    let file = File::open(archive).map_err(|e| format!("打开 {} 失败：{e}", archive.display()))?;
    let decoder = GzDecoder::new(BufReader::new(file));
    let mut tar = tar::Archive::new(decoder);
    tar.unpack(dest)
        .map_err(|e| format!("解压 {} 失败：{e}", archive.display()))
}

fn extract_zip(archive: &Path, dest: &Path) -> Result<(), String> {
    let file = File::open(archive).map_err(|e| format!("打开 {} 失败：{e}", archive.display()))?;
    let mut zip =
        zip::ZipArchive::new(file).map_err(|e| format!("读取 {} 失败：{e}", archive.display()))?;
    for index in 0..zip.len() {
        let mut entry = zip
            .by_index(index)
            .map_err(|e| format!("读取 zip 条目失败：{e}"))?;
        let Some(relative) = safe_zip_path(entry.name()) else {
            continue;
        };
        let out = dest.join(relative);
        if entry.is_dir() {
            fs::create_dir_all(&out).map_err(|e| format!("创建 {} 失败：{e}", out.display()))?;
            continue;
        }
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("创建 {} 失败：{e}", parent.display()))?;
        }
        let mut target =
            File::create(&out).map_err(|e| format!("创建 {} 失败：{e}", out.display()))?;
        std::io::copy(&mut entry, &mut target)
            .map_err(|e| format!("写 {} 失败：{e}", out.display()))?;
    }
    Ok(())
}

/// zip 条目名只接受相对路径；`..`、绝对路径、盘符一律丢掉，防 zip slip。
fn safe_zip_path(name: &str) -> Option<PathBuf> {
    let path = Path::new(name);
    let mut safe = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::Normal(part) => safe.push(part),
            _ => return None,
        }
    }
    if safe.as_os_str().is_empty() {
        None
    } else {
        Some(safe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn platform_mapping_covers_both_platforms() {
        assert_eq!(platform_dist("linux", "x86_64"), Some(("linux-x64", "tar.gz")));
        assert_eq!(platform_dist("windows", "x86_64"), Some(("win-x64", "zip")));
        assert_eq!(platform_dist("macos", "aarch64"), Some(("darwin-arm64", "tar.gz")));
        assert_eq!(platform_dist("freebsd", "x86_64"), None);
    }

    #[test]
    fn finds_project_local_pi_before_path() {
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
        let runtime = runtime_dir(dir.path());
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
        assert!(env
            .iter()
            .any(|(k, v)| k == "PI_CODING_AGENT_DIR" && v.ends_with("agent")));
    }

    #[test]
    fn checksum_matches_or_rejects() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("node.tar.gz");
        std::fs::write(&archive, b"abc").unwrap();
        let sums = dir.path().join("SHASUMS256.txt");
        std::fs::write(
            &sums,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  node.tar.gz\n",
        )
        .unwrap();
        verify_checksum(&archive, &sums, "node.tar.gz").unwrap();
        assert!(verify_checksum(&archive, &sums, "missing.tar.gz").is_err());
        std::fs::write(&sums, "00  node.tar.gz\n").unwrap();
        assert!(verify_checksum(&archive, &sums, "node.tar.gz").is_err());
    }

    #[test]
    fn extracts_tar_gz_with_top_dir() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("node.tar.gz");
        {
            let file = File::create(&archive).unwrap();
            let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
            let mut builder = tar::Builder::new(encoder);
            let mut header = tar::Header::new_gnu();
            header.set_size(4);
            header.set_mode(0o755);
            header.set_cksum();
            builder
                .append_data(&mut header, "node-vX/bin/node", &b"bin!"[..])
                .unwrap();
            builder.into_inner().unwrap().finish().unwrap();
        }
        let out = dir.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        extract_archive(&archive, &out).unwrap();
        assert_eq!(
            std::fs::read(out.join("node-vX/bin/node")).unwrap(),
            b"bin!"
        );
    }

    #[test]
    fn extracts_zip_with_top_dir() {
        use zip::write::FileOptions;
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("node.zip");
        {
            let file = File::create(&archive).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            writer
                .start_file("node-vX/bin/node.exe", FileOptions::default())
                .unwrap();
            writer.write_all(b"exe!").unwrap();
            writer.finish().unwrap();
        }
        let out = dir.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        extract_archive(&archive, &out).unwrap();
        assert_eq!(
            std::fs::read(out.join("node-vX/bin/node.exe")).unwrap(),
            b"exe!"
        );
    }

    #[test]
    fn zip_slip_is_ignored() {
        assert!(safe_zip_path("../../etc/passwd").is_none());
        assert!(safe_zip_path("/abs/path").is_none());
        assert_eq!(
            safe_zip_path("node-vX/bin/node").unwrap(),
            PathBuf::from("node-vX/bin/node")
        );
    }
}
