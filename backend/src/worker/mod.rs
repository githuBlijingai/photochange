//! worker 子进程生命周期：拉起、JSONL 收发、超时、崩溃重启。
//!
//! 三条必须保住的底线：
//! 1. stdout 脏了不能崩（第三方库 print 是常态）；
//! 2. 子进程死了，挂起请求统一失败返回，不留悬空 oneshot；
//! 3. 最多自动重启 2 次，之后停在 degraded 并暴露最后错误。

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot};

use crate::config::Config;
use crate::error::{AppError, AppResult};

pub mod protocol;
use protocol::Incoming;

/// 最多自动重启次数（PLAN 2 节）。
pub const MAX_RESTARTS: u32 = 2;
const RESTART_BACKOFF: Duration = Duration::from_millis(500);
const WRITE_QUEUE: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerState {
    Absent,
    Loading,
    Ready,
    Degraded,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerStatus {
    pub state: WorkerState,
    pub restarts: u32,
    pub last_error: Option<String>,
    pub device: Option<String>,
    pub has_torch: bool,
    /// 启动时真正预热成功的模型（来自 init 返回）。
    pub warmup: Vec<String>,
    /// 已发出、还没收到回包的请求数（队列深度；含正在执行的那条）。
    pub queue_depth: usize,
}

impl WorkerStatus {
    fn new() -> Self {
        Self {
            state: WorkerState::Loading,
            restarts: 0,
            last_error: None,
            device: None,
            has_torch: false,
            warmup: Vec::new(),
            queue_depth: 0,
        }
    }

    pub fn absent() -> Self {
        Self {
            state: WorkerState::Absent,
            restarts: 0,
            last_error: None,
            device: None,
            has_torch: false,
            warmup: Vec::new(),
            queue_depth: 0,
        }
    }
}

/// 拉起 worker 需要的一切路径。
#[derive(Debug, Clone)]
pub struct SpawnConfig {
    pub python: PathBuf,
    pub root: PathBuf,
    pub worker_dir: PathBuf,
    pub models_dir: PathBuf,
    pub device: String,
    /// 传给 worker 的额外环境变量（例如 WHITEN_WARMUP=off）。
    pub extra_env: Vec<(String, String)>,
}

impl SpawnConfig {
    pub fn from_config(config: &Config) -> Option<Self> {
        let python = config.python.clone()?;
        Some(Self {
            python,
            root: config.root.clone(),
            worker_dir: config.worker_dir.clone(),
            models_dir: config.models_dir.clone(),
            device: "auto".to_string(),
            extra_env: Vec::new(),
        })
    }
}

enum Reply {
    Ok(Value),
    Err(AppError),
}

struct Inner {
    cfg: SpawnConfig,
    status: Mutex<WorkerStatus>,
    stdin_tx: Mutex<Option<mpsc::Sender<Vec<u8>>>>,
    pending: Mutex<HashMap<String, oneshot::Sender<Reply>>>,
    child: Mutex<Option<Child>>,
    shutting_down: AtomicBool,
    /// 本次退出是超时主动 kill，而不是崩溃；不占 `MAX_RESTARTS` 预算。
    deliberate_restart: AtomicBool,
    restart_count: AtomicU32,
}

impl Inner {
    fn set_state(&self, state: WorkerState, error: Option<String>) {
        let mut guard = self.status.lock().expect("worker status poisoned");
        guard.state = state;
        guard.restarts = self.restart_count.load(Ordering::SeqCst);
        if error.is_some() {
            guard.last_error = error;
        } else if state == WorkerState::Ready {
            guard.last_error = None;
        }
    }

    fn set_error(&self, error: impl Into<String>) {
        let mut guard = self.status.lock().expect("worker status poisoned");
        guard.last_error = Some(error.into());
    }

    fn fail_pending(&self, code: &str, message: &str) {
        let drained: Vec<oneshot::Sender<Reply>> = {
            let mut pending = self.pending.lock().expect("pending poisoned");
            pending.drain().map(|(_, tx)| tx).collect()
        };
        for tx in drained {
            let _ = tx.send(Reply::Err(AppError::worker(code, message, None)));
        }
    }

    /// 拉起子进程并挂上三条管道。
    fn boot(self: &Arc<Self>) -> AppResult<()> {
        let mut cmd = Command::new(&self.cfg.python);
        cmd.arg("-u")
            .arg("-m")
            .arg("whiten_worker")
            .arg("--models-dir")
            .arg(&self.cfg.models_dir)
            .arg("--device")
            .arg(&self.cfg.device)
            .current_dir(&self.cfg.root)
            .env("PYTHONPATH", &self.cfg.worker_dir)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (key, value) in &self.cfg.extra_env {
            cmd.env(key, value);
        }

        let mut child = cmd.spawn().map_err(|err| {
            AppError::worker(
                "worker_spawn_failed",
                format!("无法启动 worker（{}）：{err}", self.cfg.python.display()),
                Some("检查 .venv 是否创建、Python 是否可用（whiten-setup deps）".into()),
            )
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| AppError::worker("worker_spawn_failed", "worker stdin 不可用", None))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AppError::worker("worker_spawn_failed", "worker stdout 不可用", None))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| AppError::worker("worker_spawn_failed", "worker stderr 不可用", None))?;

        *self.child.lock().expect("child poisoned") = Some(child);

        // 写队列：所有请求都从这里进 stdin，避免多任务交叉写半行。
        let (tx, mut rx) = mpsc::channel::<Vec<u8>>(WRITE_QUEUE);
        *self.stdin_tx.lock().expect("stdin_tx poisoned") = Some(tx);
        tokio::spawn(async move {
            let mut stdin = stdin;
            while let Some(buf) = rx.recv().await {
                if stdin.write_all(&buf).await.is_err() {
                    break;
                }
                if stdin.flush().await.is_err() {
                    break;
                }
            }
            let _ = stdin.shutdown().await;
        });

        // stdout：协议通道
        let me = self.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            loop {
                match lines.next_line().await {
                    Ok(Some(line)) => handle_line(&me, &line),
                    Ok(None) => break,
                    Err(err) => {
                        me.set_error(format!("读取 worker stdout 失败：{err}"));
                        break;
                    }
                }
            }
            me.on_child_exit();
        });

        // stderr：日志通道，转 tracing
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            loop {
                match lines.next_line().await {
                    Ok(Some(line)) => tracing::debug!(target: "whiten_worker", "{line}"),
                    Ok(None) => break,
                    Err(_) => break,
                }
            }
        });

        Ok(())
    }

    fn on_child_exit(self: &Arc<Self>) {
        self.fail_pending("worker_closed", "worker 进程已退出，请重试");
        *self.stdin_tx.lock().expect("stdin_tx poisoned") = None;
        *self.child.lock().expect("child poisoned") = None;

        if self.shutting_down.load(Ordering::SeqCst) {
            self.set_state(WorkerState::Absent, None);
            return;
        }

        let deliberate = self.deliberate_restart.swap(false, Ordering::SeqCst);
        // 超时杀进程是我们自己做的，不该消耗"连续崩溃"预算；只有真崩溃才计数。
        let attempt = if deliberate {
            self.restart_count.load(Ordering::SeqCst)
        } else {
            self.restart_count.fetch_add(1, Ordering::SeqCst) + 1
        };
        if attempt > MAX_RESTARTS {
            tracing::error!(attempts = attempt, "worker 连续退出，停止重启");
            self.set_state(
                WorkerState::Degraded,
                Some(format!("worker 连续退出 {attempt} 次，已停止自动重启")),
            );
            return;
        }

        let why = if deliberate {
            "worker 超时被杀，正在重启".to_string()
        } else {
            format!("worker 异常退出，第 {attempt} 次重启")
        };
        tracing::warn!(attempt, deliberate, "worker 退出，准备重启");
        self.set_state(WorkerState::Degraded, Some(why));

        let me = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(RESTART_BACKOFF).await;
            match me.boot() {
                Ok(()) => {
                    let worker = Worker { inner: me.clone() };
                    if let Err(err) = worker.init().await {
                        tracing::error!(error = %err, "重启后 init 失败");
                    }
                }
                Err(err) => {
                    tracing::error!(error = %err, "重启 worker 失败");
                    me.set_state(WorkerState::Degraded, Some(err.to_string()));
                }
            }
        });
    }
}

fn handle_line(inner: &Arc<Inner>, line: &str) {
    match protocol::parse_line(line) {
        Incoming::Response {
            id,
            ok,
            result,
            error,
        } => {
            let tx = inner
                .pending
                .lock()
                .expect("pending poisoned")
                .remove(&id);
            let Some(tx) = tx else {
                tracing::debug!(%id, "收到未知 id 的响应，丢弃");
                return;
            };
            let reply = match (ok, error) {
                (true, _) => Reply::Ok(result.unwrap_or(Value::Null)),
                (false, Some(err)) => Reply::Err(AppError::worker(err.code, err.message, err.hint)),
                (false, None) => Reply::Err(AppError::worker(
                    "worker_error",
                    "worker 返回失败但没有错误详情",
                    Some("看 worker stderr".into()),
                )),
            };
            let _ = tx.send(reply);
        }
        Incoming::Progress {
            stage, pct, detail, ..
        } => {
            tracing::info!(target: "worker_progress", stage = %stage, pct, detail = ?detail, "进度");
        }
        Incoming::Malformed => {
            let preview: String = line.chars().take(120).collect();
            tracing::warn!(line = %preview, "worker stdout 出现非协议行，已忽略");
        }
    }
}

#[derive(Clone)]
pub struct Worker {
    inner: Arc<Inner>,
}

impl Worker {
    /// 拉起 worker 并异步 init。init 完成前 `/health` 是 loading。
    pub async fn start(cfg: SpawnConfig) -> AppResult<Self> {
        let inner = Arc::new(Inner {
            cfg,
            status: Mutex::new(WorkerStatus::new()),
            stdin_tx: Mutex::new(None),
            pending: Mutex::new(HashMap::new()),
            child: Mutex::new(None),
            shutting_down: AtomicBool::new(false),
            deliberate_restart: AtomicBool::new(false),
            restart_count: AtomicU32::new(0),
        });
        let worker = Self { inner };
        worker.inner.boot()?;
        worker.init().await?;
        Ok(worker)
    }

    pub async fn init(&self) -> AppResult<()> {
        let timeout = protocol::timeout_for("init");
        match self
            .request_with_timeout("init", json!({}), timeout)
            .await
        {
            Ok(result) => {
                {
                    let mut status = self.inner.status.lock().expect("status poisoned");
                    status.device = result
                        .get("device")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    status.has_torch = result
                        .get("has_torch")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    status.warmup = result
                        .get("warmup")
                        .and_then(Value::as_array)
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(Value::as_str)
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                }
                // 这次 init 成功说明是"连续退出"的终点，重置计数；否则运行期
                // 多次超时重启会累计到上限，把 worker 永久停在 degraded。
                self.inner.set_state(WorkerState::Ready, None);
                tracing::info!(
                    device = ?self.inner.status.lock().expect("status poisoned").device,
                    "worker init 完成"
                );
                Ok(())
            }
            Err(err) => {
                self.inner
                    .set_state(WorkerState::Degraded, Some(err.to_string()));
                Err(err)
            }
        }
    }

    pub fn status(&self) -> WorkerStatus {
        let mut status = self.inner.status.lock().expect("status poisoned").clone();
        status.queue_depth = self
            .inner
            .pending
            .lock()
            .expect("pending poisoned")
            .len();
        status
    }

    pub async fn request(&self, method: &str, params: Value) -> AppResult<Value> {
        let timeout = protocol::timeout_for(method);
        self.request_with_timeout(method, params, timeout).await
    }

    pub async fn request_with_timeout(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> AppResult<Value> {
        let id = uuid::Uuid::new_v4().to_string();
        let (tx, rx) = oneshot::channel::<Reply>();
        self.inner
            .pending
            .lock()
            .expect("pending poisoned")
            .insert(id.clone(), tx);

        let mut buf = serde_json::to_vec(&protocol::RequestLine {
            id: &id,
            method,
            params: &params,
        })?;
        buf.push(b'\n');

        let sender = self.inner.stdin_tx.lock().expect("stdin_tx poisoned").clone();
        let Some(sender) = sender else {
            self.inner.pending.lock().expect("pending poisoned").remove(&id);
            return Err(AppError::worker(
                "worker_closed",
                "worker 未运行",
                Some("看 /health 的 worker 状态".into()),
            ));
        };

        if sender.send(buf).await.is_err() {
            self.inner.pending.lock().expect("pending poisoned").remove(&id);
            return Err(AppError::worker(
                "worker_closed",
                "worker 写入通道已关闭",
                None,
            ));
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(Reply::Ok(value))) => Ok(value),
            Ok(Ok(Reply::Err(err))) => Err(err),
            Ok(Err(_)) => Err(AppError::worker(
                "worker_closed",
                "worker 应答通道已断开",
                None,
            )),
            Err(_) => {
                self.inner
                    .pending
                    .lock()
                    .expect("pending poisoned")
                    .remove(&id);
                tracing::warn!(method, timeout = ?timeout, "worker 请求超时，强制重启");
                // 只把 pending 删掉不够：Python 还在跑，worker 是单线程
                // `for line in sys.stdin`，后面的请求会全排在它后面一起超时；
                // 而且它随时可能把文件写出来。torch 跑起来没法协作式中断，
                // 直接杀进程最干净。杀掉后 stdout EOF 会触发 on_child_exit 重启。
                self.kill_worker().await;
                Err(AppError::worker(
                    "worker_timeout",
                    format!("worker 处理 {method} 超时（{}s），已重启", timeout.as_secs()),
                    Some("检查 /health 与 worker 日志".into()),
                ))
            }
        }
    }

    /// 超时专用：杀掉当前子进程，让 `on_child_exit` 走正常重启路径。
    async fn kill_worker(&self) {
        let child = self.inner.child.lock().expect("child poisoned").take();
        let Some(mut child) = child else {
            return;
        };
        self.inner.deliberate_restart.store(true, Ordering::SeqCst);
        if let Err(err) = child.kill().await {
            tracing::warn!(error = %err, "worker 超时后 kill 失败");
        }
        // 回收僵尸；stdout 读线程看到 EOF 后会 fail 掉其它挂起请求并重启。
        let _ = child.wait().await;
    }

    /// 先礼后兵：发 shutdown，等 5 秒，再杀。
    pub async fn shutdown(&self) {
        self.inner.shutting_down.store(true, Ordering::SeqCst);
        let _ = self
            .request_with_timeout("shutdown", json!({}), Duration::from_secs(5))
            .await;
        *self.inner.stdin_tx.lock().expect("stdin_tx poisoned") = None;
        // 锁必须在 await 之前释放：单线程 runtime 下读线程会为了这把 std Mutex
        // 整条线程停住，kill().await 永远等不到，直接死锁。
        let child = self.inner.child.lock().expect("child poisoned").take();
        if let Some(mut child) = child {
            let _ = child.kill().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_serializes_snake_case() {
        let s = WorkerStatus::absent();
        let json = serde_json::to_string(&s).unwrap();
        assert!(json.contains("\"state\":\"absent\""));
        assert!(json.contains("\"has_torch\":false"));
    }

    #[test]
    fn worker_state_variants() {
        assert_eq!(
            serde_json::to_string(&WorkerState::Degraded).unwrap(),
            "\"degraded\""
        );
    }
}
