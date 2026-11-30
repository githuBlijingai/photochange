//! 环境配置与路径解析。
//!
//! 约定：项目根目录下的 `samples/`、`sessions/`、`renders/`、`models/` 四棵子树，
//! 其余位置一律不许读写。配置来源优先级：环境变量 > `.env` > 默认值。

use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};

use crate::error::{AppError, AppResult};

/// 人脸修复（GPEN）开关策略。v5.1：默认由 agent 规划时决定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestorePolicy {
    /// agent 可自由调用 `restore`，Rust 只做安全校验。
    Agent,
    /// 硬禁用，给用户留一个总闸。
    Off,
    /// 预留，不建议使用。
    Always,
}

impl RestorePolicy {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "false" | "0" | "no" | "disabled" => Self::Off,
            "always" | "on" | "true" | "1" | "yes" => Self::Always,
            _ => Self::Agent,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Off => "off",
            Self::Always => "always",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub root: PathBuf,
    pub samples_dir: PathBuf,
    pub sessions_dir: PathBuf,
    pub renders_dir: PathBuf,
    pub models_dir: PathBuf,
    /// 记忆库：三个文件，只有指纹与统计，没有图。
    pub memory_dir: PathBuf,
    pub worker_dir: PathBuf,
    /// worker 解释器；找不到任何候选时为 None，服务仍可起，只是模型能力缺席。
    pub python: Option<PathBuf>,
    pub bind: IpAddr,
    pub port: u16,
    pub restore_policy: RestorePolicy,
    pub vlm_review: bool,
    /// QC / diff 走独立 worker（不排模型队列）。默认开。
    pub fast_worker: bool,
    /// 池的 TTL 巡检间隔（秒）；0 表示不巡检，只在请求时顺带清理。
    pub ttl_poll_seconds: u64,
    /// 首次启动时自动下载三个超 GitHub 上限的权重（GPEN / MUSIQ / joint）。默认开。
    pub auto_prefetch: bool,
}

impl Config {
    /// 从环境变量与 `.env` 装配配置；项目根目录由 `WHITEN_ROOT` 或当前目录决定。
    pub fn load() -> AppResult<Self> {
        let cwd = std::env::current_dir()?;
        let explicit = std::env::var("WHITEN_ROOT")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let raw_root = match &explicit {
            Some(v) => PathBuf::from(v),
            None => cwd.clone(),
        };
        let mut root = raw_root.canonicalize().unwrap_or(raw_root);
        // Windows 上可能从别的目录启动 exe（快捷方式/双击）；如果当前目录不像项目根，
        // 就退到 exe 同级目录找 worker/。显式 WHITEN_ROOT 永远优先。
        if explicit.is_none() && !root.join("worker").is_dir() {
            if let Ok(exe) = std::env::current_exe() {
                if let Some(parent) = exe.parent() {
                    if parent.join("worker").is_dir() {
                        root = parent.to_path_buf();
                    }
                }
            }
        }
        // .env 只补缺，不覆盖已有环境变量。
        let _ = dotenvy::from_path(root.join(".env"));
        Self::from_root(root)
    }

    pub fn from_root(root: impl Into<PathBuf>) -> AppResult<Self> {
        let root = root.into();
        let bind_raw = env_or("WHITEN_BIND", "127.0.0.1");
        let bind: IpAddr = bind_raw.parse().map_err(|_| {
            AppError::bad_request_hint(
                format!("WHITEN_BIND 不是合法 IP：{bind_raw}"),
                "例如 WHITEN_BIND=127.0.0.1",
            )
        })?;

        let port_raw = env_or("WHITEN_PORT", "8765");
        let port: u16 = port_raw.parse().map_err(|_| {
            AppError::bad_request_hint(
                format!("WHITEN_PORT 不是合法端口：{port_raw}"),
                "例如 WHITEN_PORT=8765",
            )
        })?;

        let restore_policy = RestorePolicy::parse(&env_or("RESTORE_POLICY", "agent"));
        let vlm_review = matches!(
            env_or("VLM_REVIEW", "on").trim().to_ascii_lowercase().as_str(),
            "on" | "true" | "1" | "yes"
        );

        let fast_worker = !matches!(
            env_or("WHITEN_FAST_WORKER", "on").trim().to_ascii_lowercase().as_str(),
            "off" | "false" | "0" | "no"
        );
        let ttl_poll_seconds = env_or("WHITEN_TTL_POLL_SECONDS", "60")
            .trim()
            .parse()
            .unwrap_or(60);
        let auto_prefetch = !matches!(
            env_or("WHITEN_AUTO_PREFETCH", "on").trim().to_ascii_lowercase().as_str(),
            "off" | "false" | "0" | "no"
        );

        Ok(Self {
            samples_dir: root.join("samples"),
            sessions_dir: root.join("sessions"),
            renders_dir: root.join("renders"),
            models_dir: root.join("models"),
            memory_dir: root.join("memory"),
            worker_dir: root.join("worker"),
            python: resolve_python(&root),
            root,
            bind,
            port,
            restore_policy,
            vlm_review,
            fast_worker,
            ttl_poll_seconds,
            auto_prefetch,
        })
    }

    /// 确保四棵工作目录存在。首次启动即调用。
    pub fn ensure_dirs(&self) -> AppResult<()> {
        for dir in [
            &self.samples_dir,
            &self.sessions_dir,
            &self.renders_dir,
            &self.models_dir,
            &self.memory_dir,
        ] {
            std::fs::create_dir_all(dir)?;
        }
        Ok(())
    }

    /// 允许读写的三棵树，路径守卫按这个顺序判断。
    pub fn allowed_roots(&self) -> [&Path; 3] {
        [
            self.samples_dir.as_path(),
            self.sessions_dir.as_path(),
            self.renders_dir.as_path(),
        ]
    }

    /// 未指定绑定地址时只监听本机；远程访问必须显式配置并自带鉴权（后续阶段）。
    pub fn is_loopback(&self) -> bool {
        match self.bind {
            IpAddr::V4(v4) => v4 == Ipv4Addr::LOCALHOST || v4.is_loopback(),
            IpAddr::V6(v6) => v6.is_loopback(),
        }
    }
}

/// 解释器优先级：`WHITEN_PYTHON` > 项目内 `.venv` > PATH 上的默认解释器。
fn resolve_python(root: &Path) -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("WHITEN_PYTHON") {
        let p = PathBuf::from(raw.trim());
        if !p.as_os_str().is_empty() {
            if p.exists() {
                return Some(p);
            }
            // 指了但不存在：照样返回，让启动时报出真实路径，别静默回退。
            tracing::warn!(path = %p.display(), "WHITEN_PYTHON 指向不存在");
            return Some(p);
        }
    }
    let candidates = [
        root.join(".venv").join("Scripts").join("python.exe"),
        root.join(".venv").join("bin").join("python"),
        // 没有系统 Python 时，whiten-setup deps 下载的 embeddable Python。
        root.join(".python").join("python.exe"),
        root.join(".python").join("bin").join("python3"),
    ];
    for candidate in candidates {
        if candidate.exists() {
            return Some(candidate);
        }
    }
    if cfg!(windows) {
        Some(PathBuf::from("python"))
    } else {
        Some(PathBuf::from("python3"))
    }
}

fn env_or(key: &str, default: &str) -> String {
    match std::env::var(key) {
        Ok(v) if !v.trim().is_empty() => v,
        _ => default.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_policy_three_states() {
        assert_eq!(RestorePolicy::parse("agent"), RestorePolicy::Agent);
        assert_eq!(RestorePolicy::parse("AGENT"), RestorePolicy::Agent);
        assert_eq!(RestorePolicy::parse("off"), RestorePolicy::Off);
        assert_eq!(RestorePolicy::parse("false"), RestorePolicy::Off);
        assert_eq!(RestorePolicy::parse("always"), RestorePolicy::Always);
        assert_eq!(RestorePolicy::parse(""), RestorePolicy::Agent);
        assert_eq!(RestorePolicy::parse("乱写"), RestorePolicy::Agent);
    }

    #[test]
    fn dirs_are_under_root() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config::from_root(dir.path()).unwrap();
        assert_eq!(cfg.samples_dir, dir.path().join("samples"));
        assert_eq!(cfg.sessions_dir, dir.path().join("sessions"));
        assert_eq!(cfg.renders_dir, dir.path().join("renders"));
        assert_eq!(cfg.models_dir, dir.path().join("models"));
        assert_eq!(cfg.memory_dir, dir.path().join("memory"));
        cfg.ensure_dirs().unwrap();
        assert!(cfg.samples_dir.is_dir());
        assert!(cfg.models_dir.is_dir());
    }

    #[test]
    fn loopback_detection() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config::from_root(dir.path()).unwrap();
        assert_eq!(cfg.bind, IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert!(cfg.is_loopback());
    }
}
