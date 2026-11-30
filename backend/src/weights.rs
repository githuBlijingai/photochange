//! 外部权重的首次启动自动下载。
//!
//! 三个权重超过 GitHub 单文件上限，不在仓库里：GPEN（271MB）、MUSIQ（104MB）、
//! joint（218MB）。正常使用时不该让用户先读 README 再手动 `curl`：
//!
//! 1. `whiten-setup launch` 在起服务之前先跑 `whiten_worker.prefetch`，进度直接打在终端；
//! 2. 直接起 `whiten-server` 时，本模块在后台拉起同一个 prefetch，不阻塞服务；
//! 3. 状态进 `/health` 的 `weights`，下载期间 `/restore` 返回 503 并带进度；
//! 4. **只有下载失败（或 `WHITEN_AUTO_PREFETCH=off`）才提示手动下载**，
//!    见 README「手动下载的权重」。
//!
//! 具体的大小与 SHA-256 校验只在 `worker/whiten_worker/prefetch.py` 里维护一份，
//! 这里只做“文件在不在”的粗判，避免两处常量漂移。

use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

use crate::config::Config;
use crate::error::AppError;

/// 关掉自动下载（离线机器 / CI）。默认开。
pub const AUTO_ENV: &str = "WHITEN_AUTO_PREFETCH";
/// 失败后给用户的手动兜底说明。
pub const MANUAL_HINT: &str =
    "按 README「手动下载的权重」用 curl（Windows 用 Invoke-WebRequest）手动下载，或重跑 whiten-setup prefetch";

#[derive(Clone, Copy, Debug)]
pub struct ExternalWeight {
    pub name: &'static str,
    pub path: &'static str,
    pub label: &'static str,
    /// 缺了它哪个能力不可用，直接写进 503 的 message。
    pub effect: &'static str,
}

pub const EXTERNAL: [ExternalWeight; 3] = [
    ExternalWeight {
        name: "gpen",
        path: "models/gpen/pytorch_model.pt",
        label: "GPEN 人脸修复",
        effect: "人脸修复（/restore）",
    },
    ExternalWeight {
        name: "musiq",
        path: "models/musiq/musiq_koniq_ckpt-e95806b9.pth",
        label: "MUSIQ 质量分",
        effect: "画质分（/metrics 会降级为手工分）",
    },
    ExternalWeight {
        name: "joint",
        path: "models/retouch/joint_20210926.pth",
        label: "joint 去瑕疵",
        effect: "去瑕疵（blemish_remove，尚未实现）",
    },
];

fn weight(name: &str) -> Option<&'static ExternalWeight> {
    EXTERNAL.iter().find(|w| w.name == name)
}

/// 缺哪些外部权重（只判存在性；大小/SHA-256 由 prefetch 负责）。
pub fn missing(root: &Path) -> Vec<&'static str> {
    EXTERNAL
        .iter()
        .filter(|w| !root.join(w.path).is_file())
        .map(|w| w.name)
        .collect()
}

/// `/health` 里的 `weights` 字段，同时是 503 措辞的依据。
#[derive(Clone, Debug, Serialize)]
pub struct WeightsStatus {
    /// 由服务端托管（`AppState::new` 的默认值是 false，测试/嵌入式不启用这套判断）。
    pub managed: bool,
    pub auto: bool,
    /// ready / downloading / failed / disabled
    pub state: &'static str,
    /// 目前仍缺的权重名。
    pub missing: Vec<&'static str>,
    /// 下载进度或失败原因（最近一行 prefetch 输出）。
    pub detail: Option<String>,
    pub hint: Option<String>,
}

impl WeightsStatus {
    /// 不托管：类库/测试里默认就是这个，行为与加这个功能之前完全一致。
    pub fn unmanaged() -> Self {
        Self {
            managed: false,
            auto: false,
            state: "ready",
            missing: Vec::new(),
            detail: None,
            hint: None,
        }
    }

    /// 启动时同步探测：返回时状态已确定（该下载的已经是 downloading）。
    pub fn probe(config: &Config) -> Self {
        let missing = missing(&config.root);
        if missing.is_empty() {
            return Self {
                managed: true,
                auto: config.auto_prefetch,
                state: "ready",
                missing,
                detail: None,
                hint: None,
            };
        }
        if config.auto_prefetch {
            Self {
                managed: true,
                auto: true,
                state: "downloading",
                missing,
                detail: Some("准备下载……".into()),
                hint: None,
            }
        } else {
            Self {
                managed: true,
                auto: false,
                state: "disabled",
                missing,
                detail: Some(format!("{AUTO_ENV}=off，跳过自动下载")),
                hint: Some(MANUAL_HINT.into()),
            }
        }
    }

    pub fn is_downloading(&self) -> bool {
        self.state == "downloading"
    }

    /// 每次读状态时用磁盘实际情况校正：用户在服务运行期间手动下好了权重、
    /// 或 `whiten-setup launch` 先下载再拉起服务，都不会被旧的 missing 列表误拦。
    pub fn refreshed(mut self, root: &Path) -> Self {
        if !self.managed {
            return self;
        }
        let now_missing = missing(root);
        if now_missing.is_empty() && self.state != "downloading" {
            self.state = "ready";
            self.detail = Some("已就绪（磁盘上已有权重）".into());
            self.hint = None;
        }
        self.missing = now_missing;
        self
    }

    /// `/restore` 前置闸门：只有确认缺这个权重才拦，且不扣配额。
    pub fn gate_error(&self, name: &str) -> Option<AppError> {
        if !self.managed || !self.missing.iter().any(|m| *m == name) {
            return None;
        }
        let Some(weight) = weight(name) else {
            return None;
        };
        if self.is_downloading() {
            let progress = self
                .detail
                .as_deref()
                .filter(|d| !d.is_empty())
                .unwrap_or("准备中");
            return Some(AppError::worker(
                "model_unavailable",
                format!("{} 权重正在自动下载（{progress}），现在还不能{}", weight.label, weight.effect),
                Some("首次启动会在后台下载，不阻塞其它功能；进度见 GET /health 的 weights.detail，稍后重试".into()),
            ));
        }
        let reason = self
            .detail
            .as_deref()
            .filter(|d| !d.trim().is_empty())
            .map(|d| format!("；上次失败：{d}"))
            .unwrap_or_default();
        Some(AppError::worker(
            "model_unavailable",
            format!("{} 权重缺失，{}不可用{reason}", weight.label, weight.effect),
            Some(MANUAL_HINT.into()),
        ))
    }
}

/// 后台下载。返回时已经把状态切成 downloading，调用方可以立即对外服务。
pub fn autostart(config: Config, status: Arc<Mutex<WeightsStatus>>) {
    let downloading = {
        let guard = status.lock().expect("weights mutex poisoned");
        guard.is_downloading()
    };
    if !downloading {
        return;
    }
    tokio::spawn(async move {
        run(config, status).await;
    });
}

async fn run(config: Config, status: Arc<Mutex<WeightsStatus>>) {
    let Some(python) = config.python.clone() else {
        finish_failed(
            &status,
            config.root.as_path(),
            "找不到 Python 解释器，无法自动下载".to_string(),
        );
        return;
    };
    let worker_dir = config.root.join("worker");
    if !worker_dir.is_dir() {
        finish_failed(
            &status,
            config.root.as_path(),
            format!("找不到 {}", worker_dir.display()),
        );
        return;
    }

    tracing::info!(
        root = %config.root.display(),
        missing = ?status.lock().expect("weights mutex poisoned").missing,
        "外部权重缺失，开始后台自动下载"
    );

    let mut command = Command::new(&python);
    command
        .current_dir(&worker_dir)
        .arg("-m")
        .arg("whiten_worker.prefetch")
        .arg("--root")
        .arg(&config.root)
        .arg("--only")
        .arg("gpen,musiq,joint")
        .env("PYTHONUNBUFFERED", "1")
        .env("HF_HOME", config.models_dir.join("hf"))
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("MODELSCOPE_CACHE", config.models_dir.join("modelscope"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(err) => {
            finish_failed(
                &status,
                config.root.as_path(),
                format!("启动 {} 失败：{err}", python.display()),
            );
            return;
        }
    };

    if let Some(stderr) = child.stderr.take() {
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(raw)) = lines.next_line().await {
            let line = raw.trim().to_string();
            if line.is_empty() {
                continue;
            }
            // prefetch 的进度行以两个空格缩进；详细信息留在 debug，避免刷屏。
            if raw.starts_with("  ") {
                tracing::debug!(target: "weights", "{line}");
            } else {
                tracing::info!(target: "weights", "{line}");
            }
            let mut guard = status.lock().expect("weights mutex poisoned");
            guard.detail = Some(truncate(&line, 200));
        }
    }

    let result = child.wait().await;
    let root = config.root.clone();
    let still_missing = missing(&root);
    let mut guard = status.lock().expect("weights mutex poisoned");
    guard.missing = still_missing.clone();
    match result {
        Ok(exit) if exit.success() && still_missing.is_empty() => {
            guard.state = "ready";
            guard.detail = Some("已自动下载并通过大小/SHA-256 校验".into());
            guard.hint = None;
            drop(guard);
            tracing::info!("外部权重已全部就绪");
        }
        Ok(exit) => {
            let why = format!(
                "prefetch 退出码 {:?}，仍缺：{}",
                exit.code(),
                if still_missing.is_empty() {
                    "无".into()
                } else {
                    still_missing.join("、")
                }
            );
            guard.state = "failed";
            guard.detail = Some(why.clone());
            guard.hint = Some(MANUAL_HINT.into());
            drop(guard);
            tracing::warn!(reason = %why, hint = MANUAL_HINT, "外部权重自动下载未完成");
        }
        Err(err) => {
            guard.state = "failed";
            guard.detail = Some(format!("等待下载进程失败：{err}"));
            guard.hint = Some(MANUAL_HINT.into());
            drop(guard);
            tracing::warn!(error = %err, hint = MANUAL_HINT, "外部权重自动下载未完成");
        }
    }
}

fn finish_failed(status: &Arc<Mutex<WeightsStatus>>, root: &Path, message: String) {
    let still_missing = missing(root);
    let mut guard = status.lock().expect("weights mutex poisoned");
    guard.state = "failed";
    guard.missing = still_missing;
    guard.detail = Some(message.clone());
    guard.hint = Some(MANUAL_HINT.into());
    drop(guard);
    tracing::warn!(reason = %message, hint = MANUAL_HINT, "外部权重自动下载未完成");
}

fn truncate(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let cut: String = text.chars().take(max).collect();
    format!("{cut}…")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root() -> tempfile::TempDir {
        tempfile::tempdir().expect("tempdir")
    }

    #[test]
    fn reports_all_three_when_empty() {
        let dir = temp_root();
        assert_eq!(missing(dir.path()), vec!["gpen", "musiq", "joint"]);
    }

    #[test]
    fn ready_only_when_files_exist() {
        let dir = temp_root();
        for weight in EXTERNAL.iter().take(2) {
            let path = dir.path().join(weight.path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"x").unwrap();
        }
        assert_eq!(missing(dir.path()), vec!["joint"]);
        let status = WeightsStatus {
            managed: true,
            auto: true,
            state: "downloading",
            missing: vec!["joint"],
            detail: Some("  12.0MB / 218.0MB（5%）".into()),
            hint: None,
        };
        assert!(status.gate_error("gpen").is_none());
        let err = status.gate_error("joint").expect("joint 应被拦下");
        assert_eq!(err.code(), "model_unavailable");
        assert!(err.to_string().contains("正在自动下载"));
    }

    #[test]
    fn failure_points_at_manual_steps() {
        let status = WeightsStatus {
            managed: true,
            auto: true,
            state: "failed",
            missing: vec!["gpen"],
            detail: Some("连不上：timed out".into()),
            hint: Some(MANUAL_HINT.into()),
        };
        let err = status.gate_error("gpen").expect("应被拦下");
        assert!(err.to_string().contains("GPEN"));
        let AppError::Worker { hint, .. } = err else {
            panic!("应为 worker 错误");
        };
        let hint = hint.expect("必须有兜底提示");
        assert!(hint.contains("README"));
        assert!(hint.contains("whiten-setup prefetch"));
    }

    #[test]
    fn refreshed_clears_stale_missing() {
        let dir = temp_root();
        let mut status = WeightsStatus {
            managed: true,
            auto: true,
            state: "failed",
            missing: vec!["gpen"],
            detail: Some("连不上".into()),
            hint: Some(MANUAL_HINT.into()),
        };
        for weight in EXTERNAL {
            let path = dir.path().join(weight.path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"x").unwrap();
        }
        status = status.refreshed(dir.path());
        assert!(status.missing.is_empty());
        assert_eq!(status.state, "ready");
        assert!(status.hint.is_none());
        assert!(status.gate_error("gpen").is_none());
    }

    #[test]
    fn unmanaged_never_blocks() {
        let status = WeightsStatus::unmanaged();
        assert!(status.gate_error("gpen").is_none());
    }

    #[test]
    fn long_detail_is_truncated() {
        assert_eq!(truncate("一二三四", 3), "一二三…");
        assert_eq!(truncate("abc", 3), "abc");
    }
}
