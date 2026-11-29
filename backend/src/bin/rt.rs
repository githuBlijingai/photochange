//! rt：Pi 的工具入口。薄封装 HTTP，本地和远程用同一个二进制。
//!
//! 阶段 10 实现真实调用；这里先把子命令契约钉死，避免后面改命令行。

use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "rt", version, about = "人像精修后端 CLI（Pi 的工具入口）")]
struct Cli {
    /// 后端地址；远程调用时指到目标机器
    #[arg(long, env = "WHITEN_SERVER", default_value = "http://127.0.0.1:8765", global = true)]
    server: String,

    /// 只输出 JSON，便于 agent 解析
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
#[allow(dead_code)]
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
        #[arg(long, default_value_t = 1.0)]
        degree: f64,
    },
    /// 美白匀肤
    Whiten {
        #[arg(long, default_value_t = 1.0)]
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
        #[arg(long, default_value = "skin")]
        region: String,
        #[arg(long, default_value_t = 1.0)]
        strength: f64,
        #[arg(long)]
        reason: Option<String>,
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
        #[arg(long, default_value_t = 512)]
        size: u32,
    },
    /// 回退一步
    Undo,
    /// 生成预览图
    Preview,
    /// 导出到 renders/
    Export,
    /// 常驻池状态
    Pool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let name = cli.cmd_name();
    let message = format!(
        "rt {name} 将在阶段 10 实现（当前 server={}, json={}）。\n\
         现阶段请直接用 whiten-server 的 HTTP 端点，或参考 PLAN 第 10 节。",
        cli.server, cli.json
    );
    eprintln!("{message}");
    ExitCode::from(3)
}

impl Cli {
    fn cmd_name(&self) -> &'static str {
        match self.cmd {
            Cmd::Health => "health",
            Cmd::Session { .. } => "session",
            Cmd::Analyze => "analyze",
            Cmd::Oneclick => "oneclick",
            Cmd::Retouch { .. } => "retouch",
            Cmd::Whiten { .. } => "whiten",
            Cmd::Upscale => "upscale",
            Cmd::Restore { .. } => "restore",
            Cmd::Op { .. } => "op",
            Cmd::Qc => "qc",
            Cmd::Diff { .. } => "diff",
            Cmd::Identity { .. } => "identity",
            Cmd::Crop { .. } => "crop",
            Cmd::Undo => "undo",
            Cmd::Preview => "preview",
            Cmd::Export => "export",
            Cmd::Pool => "pool",
        }
    }
}
