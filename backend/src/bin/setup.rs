//! whiten-setup：首次部署向导。全部交互在终端完成，不打开浏览器。
//!
//! 阶段 14 实现；这里先钉住子命令。

use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "whiten-setup", version, about = "人像精修后端部署向导")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
#[allow(dead_code)]
enum Cmd {
    /// 检查 Python 3.12 / Node >= 20 / cargo / 磁盘余量
    Check,
    /// 建 .venv 并按 pip.ini 镜像装依赖
    Deps,
    /// 下载并校验全部模型权重
    Prefetch,
    /// 交互向导，写入 .env
    Config,
    /// 确保服务健康后拉起 pi
    Launch,
    /// check -> deps -> prefetch -> config
    All,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let name = match cli.cmd {
        Cmd::Check => "check",
        Cmd::Deps => "deps",
        Cmd::Prefetch => "prefetch",
        Cmd::Config => "config",
        Cmd::Launch => "launch",
        Cmd::All => "all",
    };
    eprintln!("whiten-setup {name} 将在阶段 14 实现。");
    ExitCode::from(3)
}
