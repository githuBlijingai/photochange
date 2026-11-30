//! 人像精修 Agent 后端。
//!
//! 分层：`config` 装配环境 → `guard` 做全部安全判定 → `session` 持有状态 →
//! `api` 对外暴露 HTTP。Python worker 通过子进程协议接入（阶段 2）。

pub mod api;
pub mod config;
pub mod download;
pub mod error;
pub mod guard;
pub mod memory;
pub mod pi_runtime;
pub mod session;
pub mod weights;
pub mod worker;

/// 版本号进 `/health`，便于和 `.pi` 侧的期望版本对齐。
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
