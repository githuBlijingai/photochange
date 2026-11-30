//! rt：Pi 的工具入口。薄封装 HTTP，本地和远程用同一个二进制。
//!
//! 规矩（PLAN 8.3）：
//! - 成功退出码 0；后端返回错误退出码 1；连不上/参数错误退出码 2；
//! - 失败一律把中文原因与 hint 打到 stderr；
//! - `--json` 只输出 JSON，便于 agent 解析；
//! - `rt session <img>` 记住当前会话，后续命令不用重复传 image_id；
//!   任何命令都可以用全局 `--image` 覆盖。

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Parser)]
#[command(name = "rt", version, about = "人像精修后端 CLI（Pi 的工具入口）")]
struct Cli {
    /// 后端地址；远程调用时指到目标机器
    #[arg(long, env = "WHITEN_SERVER", default_value = "http://127.0.0.1:8765", global = true)]
    server: String,

    /// 只输出 JSON，便于 agent 解析
    #[arg(long, global = true)]
    json: bool,

    /// 覆盖当前会话（默认用 `rt session` 记住的那个）
    #[arg(long, global = true)]
    image: Option<String>,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 服务与 worker 状态
    Health,
    /// 载入图片创建会话
    Session {
        /// 图片路径（必须在 samples/ 内）
        input: String,
    },
    /// 人脸门禁 + 初始指标
    Analyze,
    /// 确定性一键精修
    Oneclick,
    /// 磨皮 / 去瑕疵
    Retouch {
        #[arg(long, default_value_t = 0.7)]
        degree: f64,
    },
    /// 美白匀肤
    Whiten {
        #[arg(long, default_value_t = 0.35)]
        strength: f64,
    },
    /// 4x 超分（每会话 1 次）
    Upscale,
    /// 人脸修复（GPEN，生成式，需 identity 复核）
    Restore {
        #[arg(long)]
        reason: String,
    },
    /// 局部算子
    Op {
        /// 算子名，见 PLAN 5.2 白名单
        name: String,
        #[arg(long, default_value = "all")]
        region: String,
        #[arg(long, default_value_t = 1.0)]
        strength: f64,
    },
    /// 确定性 QC 报告
    Qc,
    /// 两个产物的数值差异
    Diff { a: String, b: String },
    /// 两张图的身份相似度
    Identity { a: String, b: String },
    /// 100% 局部裁片（VLM 用）
    Crop {
        #[arg(long, default_value_t = 0)]
        face: usize,
        /// 长边像素；0 = 保持原始像素
        #[arg(long, default_value_t = 512)]
        size: u32,
    },
    /// 回退一步
    Undo,
    /// 生成预览图（长边 1024）
    Preview {
        #[arg(long, default_value_t = 1024)]
        max_side: u32,
    },
    /// 导出到 renders/
    Export {
        /// QC 有 fail 时仍然导出（identity 不过不能绕过）
        #[arg(long)]
        force: bool,
    },
    /// 常驻池状态
    Pool,
}

#[derive(Debug)]
enum CliError {
    /// 后端明确返回的错误（4xx/5xx）
    Api {
        status: u16,
        code: String,
        message: String,
        hint: Option<String>,
    },
    /// 连不上、超时、响应不是 JSON
    Net(String),
}

impl CliError {
    fn exit_code(&self) -> u8 {
        match self {
            Self::Api { .. } => 1,
            Self::Net(_) => 2,
        }
    }

    fn print(&self) {
        match self {
            Self::Api {
                status,
                code,
                message,
                hint,
            } => {
                eprintln!("错误（HTTP {status}，{code}）：{message}");
                if let Some(hint) = hint {
                    eprintln!("提示：{hint}");
                }
            }
            Self::Net(message) => eprintln!("连不上后端：{message}"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct Context {
    server: String,
    image_id: String,
}

fn context_path() -> PathBuf {
    let root = std::env::var("WHITEN_ROOT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    root.join(".rt-context.json")
}

fn load_context() -> Option<Context> {
    let raw = std::fs::read_to_string(context_path()).ok()?;
    serde_json::from_str(&raw).ok()
}

fn save_context(ctx: &Context) -> Result<(), String> {
    let path = context_path();
    let body = serde_json::to_string_pretty(ctx).map_err(|e| e.to_string())?;
    std::fs::write(&path, body).map_err(|e| format!("写 {} 失败：{e}", path.display()))
}

fn endpoint(server: &str, path: &str) -> String {
    format!(
        "{}/{}",
        server.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

/// 哪个命令算"长任务"：要等真模型，超时给足。
fn timeout_for(cmd: &Cmd) -> Duration {
    match cmd {
        Cmd::Upscale | Cmd::Oneclick | Cmd::Restore { .. } => Duration::from_secs(1800),
        _ => Duration::from_secs(120),
    }
}

fn call(
    cli: &Cli,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> Result<Value, CliError> {
    let agent = ureq::AgentBuilder::new().timeout(timeout_for(&cli.cmd)).build();
    let url = endpoint(&cli.server, path);
    let response = match method {
        "GET" => agent.get(&url).call(),
        "POST" => match body {
            Some(body) => agent.post(&url).send_json(body),
            None => agent.post(&url).send_json(json!({})),
        },
        other => return Err(CliError::Net(format!("不支持的 method：{other}"))),
    };

    match response {
        Ok(resp) => resp.into_json::<Value>().map_err(|e| {
            CliError::Net(format!("后端返回的不是 JSON（{url}）：{e}"))
        }),
        Err(ureq::Error::Status(status, resp)) => {
            let text = resp.into_string().unwrap_or_default();
            let value: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
            let error = value.get("error").cloned().unwrap_or(Value::Null);
            Err(CliError::Api {
                status,
                code: error
                    .get("code")
                    .and_then(Value::as_str)
                    .unwrap_or("http_error")
                    .to_string(),
                message: error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or(text.as_str())
                    .to_string(),
                hint: error
                    .get("hint")
                    .and_then(Value::as_str)
                    .map(str::to_string),
            })
        }
        Err(ureq::Error::Transport(err)) => {
            Err(CliError::Net(format!("{url}：{err}")))
        }
    }
}

impl Cli {
    fn image_id(&self) -> Result<String, CliError> {
        if let Some(image) = &self.image {
            if !image.trim().is_empty() {
                return Ok(image.clone());
            }
        }
        let ctx = load_context().ok_or_else(|| {
            CliError::Api {
                status: 0,
                code: "no_session".into(),
                message: "还没有当前会话".into(),
                hint: Some("先跑 `rt session samples/xxx.jpg`，或加 --image <id>".into()),
            }
        })?;
        Ok(ctx.image_id)
    }

    fn run(&self) -> Result<Value, CliError> {
        match &self.cmd {
            Cmd::Health => call(self, "GET", "/health", None),
            Cmd::Session { input } => {
                let value = call(self, "POST", "/session", Some(json!({ "input": input })))?;
                let image_id = value
                    .get("image_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| CliError::Net("后端没有返回 image_id".into()))?;
                save_context(&Context {
                    server: self.server.clone(),
                    image_id: image_id.to_string(),
                })
                .map_err(CliError::Net)?;
                Ok(value)
            }
            Cmd::Analyze => {
                let id = self.image_id()?;
                call(self, "POST", "/analyze", Some(json!({ "image_id": id })))
            }
            Cmd::Oneclick => {
                let id = self.image_id()?;
                call(self, "POST", "/oneclick", Some(json!({ "image_id": id })))
            }
            Cmd::Retouch { degree } => {
                let id = self.image_id()?;
                call(
                    self,
                    "POST",
                    "/retouch",
                    Some(json!({ "image_id": id, "degree": degree })),
                )
            }
            Cmd::Whiten { strength } => {
                let id = self.image_id()?;
                call(
                    self,
                    "POST",
                    "/whiten",
                    Some(json!({ "image_id": id, "strength": strength })),
                )
            }
            Cmd::Upscale => {
                let id = self.image_id()?;
                call(self, "POST", "/upscale", Some(json!({ "image_id": id })))
            }
            Cmd::Restore { reason } => {
                let id = self.image_id()?;
                call(
                    self,
                    "POST",
                    "/restore",
                    Some(json!({ "image_id": id, "reason": reason })),
                )
            }
            Cmd::Op {
                name,
                region,
                strength,
            } => {
                let id = self.image_id()?;
                call(
                    self,
                    "POST",
                    "/op",
                    Some(json!({
                        "image_id": id,
                        "op": name,
                        "region": region,
                        "strength": strength,
                    })),
                )
            }
            Cmd::Qc => {
                let id = self.image_id()?;
                call(self, "GET", &format!("/qc/{id}"), None)
            }
            Cmd::Diff { a, b } => call(self, "POST", "/diff", Some(json!({ "a": a, "b": b }))),
            Cmd::Identity { a, b } => {
                call(self, "POST", "/identity", Some(json!({ "a": a, "b": b })))
            }
            Cmd::Crop { face, size } => {
                let id = self.image_id()?;
                call(
                    self,
                    "GET",
                    &format!("/crop/{id}?face={face}&size={size}"),
                    None,
                )
            }
            Cmd::Undo => {
                let id = self.image_id()?;
                call(self, "POST", &format!("/session/{id}/undo"), None)
            }
            Cmd::Preview { max_side } => {
                let id = self.image_id()?;
                call(
                    self,
                    "GET",
                    &format!("/preview/{id}?max_side={max_side}"),
                    None,
                )
            }
            Cmd::Export { force } => {
                let id = self.image_id()?;
                call(
                    self,
                    "POST",
                    "/export",
                    Some(json!({ "image_id": id, "force": force })),
                )
            }
            Cmd::Pool => call(self, "GET", "/pool", None),
        }
    }
}

fn text(value: &Value, key: &str) -> String {
    match value.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => "-".into(),
        Some(other) => other.to_string(),
    }
}

fn print_human(cmd: &Cmd, value: &Value) {
    match cmd {
        Cmd::Retouch { .. } | Cmd::Whiten { .. } | Cmd::Op { .. } => {
            let result = &value["result"];
            println!(
                "op={} pointer={} qc_pass={}",
                text(result, "op"),
                value["session"]["pointer"].as_u64().unwrap_or(0),
                result["qc"]["pass"].as_bool().unwrap_or(false),
            );
        }
        Cmd::Upscale => {
            let result = &value["result"];
            println!(
                "size={}x{} pointer={}",
                result["width"].as_u64().unwrap_or(0),
                result["height"].as_u64().unwrap_or(0),
                value["session"]["pointer"].as_u64().unwrap_or(0),
            );
        }
        Cmd::Restore { .. } => {
            println!(
                "applied={} identity_cosine={} pointer={}",
                value["applied"].as_bool().unwrap_or(false),
                text(&value["identity"], "cosine"),
                value["session"]["pointer"].as_u64().unwrap_or(0),
            );
        }
        Cmd::Health => {
            println!(
                "state={} worker={} device={} restarts={}",
                text(value, "state"),
                value["worker"]["state"].as_str().unwrap_or("-"),
                value["device"].as_str().unwrap_or("-"),
                value["worker"]["restarts"].as_u64().unwrap_or(0),
            );
        }
        Cmd::Session { .. } => {
            println!(
                "image_id={} {}x{} faces={} gate={}",
                text(value, "image_id"),
                value["width"].as_u64().unwrap_or(0),
                value["height"].as_u64().unwrap_or(0),
                value["faces"].as_u64().unwrap_or(0),
                value["gate"]["verdict"].as_str().unwrap_or("-"),
            );
        }
        Cmd::Analyze => {
            println!("verdict={}", text(value, "verdict"));
            if let Some(list) = value["warnings"].as_array() {
                for warning in list {
                    if let Some(warning) = warning.as_str() {
                        println!("warning: {warning}");
                    }
                }
            }
        }
        Cmd::Qc => {
            println!(
                "pass={} fail={} warn={}",
                value["pass"].as_bool().unwrap_or(false),
                value["fail_count"].as_u64().unwrap_or(0),
                value["warn_count"].as_u64().unwrap_or(0),
            );
            if let Some(suggest) = value.get("suggest").filter(|v| !v.is_null()) {
                println!("suggest={suggest}");
            }
        }
        Cmd::Diff { .. } => {
            println!(
                "psnr={} ssim={} outside_mask_changed_px={}",
                text(value, "psnr"),
                text(value, "ssim"),
                text(value, "outside_mask_changed_px"),
            );
        }
        Cmd::Identity { .. } => {
            println!(
                "cosine={} pass={} aligned={} verdict={}",
                text(value, "cosine"),
                value["pass"].as_bool().unwrap_or(false),
                value["aligned"].as_bool().unwrap_or(false),
                text(value, "verdict"),
            );
        }
        Cmd::Export { .. } => {
            println!(
                "path={} pointer={} {}x{}",
                text(value, "path"),
                value["pointer"].as_u64().unwrap_or(0),
                value["width"].as_u64().unwrap_or(0),
                value["height"].as_u64().unwrap_or(0),
            );
        }
        Cmd::Preview { .. } | Cmd::Crop { .. } => {
            println!(
                "path={} {}x{} scale={}",
                text(value, "path"),
                value["width"].as_u64().unwrap_or(0),
                value["height"].as_u64().unwrap_or(0),
                text(value, "scale"),
            );
        }
        Cmd::Pool => {
            println!(
                "used_mb={} hot={}",
                value["used_mb"].as_u64().unwrap_or(0),
                value["hot"],
            );
        }
        Cmd::Undo => {
            println!(
                "pointer={} current={}",
                value["pointer"].as_u64().unwrap_or(0),
                text(value, "current"),
            );
        }
        Cmd::Oneclick => {
            println!(
                "pointer={} stopped={} qc_pass={}",
                value["session"]["pointer"].as_u64().unwrap_or(0),
                value["stopped"].to_string(),
                value["session"]["artifacts"]
                    .as_array()
                    .and_then(|a| a.last())
                    .and_then(|a| a["qc"]["pass"].as_bool())
                    .unwrap_or(false),
            );
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.run() {
        Ok(value) => {
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&value).unwrap_or_default());
            } else {
                print_human(&cli.cmd, &value);
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            err.print();
            ExitCode::from(err.exit_code())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_joins_without_double_slash() {
        assert_eq!(
            endpoint("http://127.0.0.1:8765/", "/health"),
            "http://127.0.0.1:8765/health"
        );
        assert_eq!(
            endpoint("http://host:1", "session/1"),
            "http://host:1/session/1"
        );
    }

    #[test]
    fn error_exit_codes_are_stable() {
        let api = CliError::Api {
            status: 409,
            code: "conflict".into(),
            message: "x".into(),
            hint: None,
        };
        assert_eq!(api.exit_code(), 1);
        assert_eq!(CliError::Net("down".into()).exit_code(), 2);
    }
}
