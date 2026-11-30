//! whiten-server：仅监听本机的 HTTP 服务。

use std::time::Duration;

use anyhow::Context;
use serde_json::json;
use tracing_subscriber::EnvFilter;

use whiten_backend::api::AppState;
use whiten_backend::config::Config;
use whiten_backend::worker::{SpawnConfig, Worker};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_writer(std::io::stderr)
        .init();

    let config = Config::load().context("读取配置失败")?;
    config.ensure_dirs().context("创建项目目录失败")?;

    if !config.is_loopback() {
        tracing::warn!(
            bind = %config.bind,
            "当前监听地址不是 127.0.0.1；远程访问需要显式鉴权，鉴权尚未实现"
        );
    }

    let addr = (config.bind, config.port);
    let addr_text = format!("{}:{}", config.bind, config.port);
    let mut state = AppState::new(config.clone()).context("初始化状态失败")?;

    // 三个超 GitHub 上限的外部权重：启动时探测，缺了就后台下载，不阻塞 /health。
    // 下载期间 /restore 返回 503（带进度），其它功能照常。
    let weights = std::sync::Arc::new(std::sync::Mutex::new(
        whiten_backend::weights::WeightsStatus::probe(&config),
    ));
    state = state.attach_weights(weights.clone());
    whiten_backend::weights::autostart(config.clone(), weights);

    if !config.worker_dir.is_dir() {
        tracing::error!(
            path = %config.worker_dir.display(),
            "worker 目录不存在：当前目录不像完整包。请用 whiten-setup launch，或把解压包里的 worker/ 放在 exe 同级"
        );
    }

    // worker 起不来不影响服务本身：/health 会如实报 degraded，模型能力缺席。
    let mut shutdown_workers: Vec<Worker> = Vec::new();
    if let Some(spawn) = SpawnConfig::from_config(&config) {
        match Worker::start(spawn.clone()).await {
            Ok(worker) => {
                state = state.attach_worker(worker.clone());
                shutdown_workers.push(worker.clone());
                let status = worker.status();
                tracing::info!(?status.state, device = ?status.device, "模型 worker 已就绪");
            }
            Err(err) => tracing::error!(error = %err, "worker 启动失败，服务以降级模式运行"),
        }

        // QC 快通道：第二个 worker，不预热任何模型，只跑 numpy/cv2 的确定性检查。
        // 单进程 worker 是串行 JSONL，一次 4 分钟的超分会把 /qc 一起堵死（PLAN 7.3）。
        if config.fast_worker {
            let mut fast = spawn;
            fast.extra_env.push(("WHITEN_WARMUP".to_string(), "off".to_string()));
            match Worker::start(fast).await {
                Ok(worker) => {
                    state = state.attach_fast_worker(worker.clone());
                    shutdown_workers.push(worker);
                    tracing::info!("QC 快通道 worker 已就绪");
                }
                Err(err) => tracing::warn!(error = %err, "QC 快通道启动失败，QC 退回模型 worker"),
            }
        }

        // TTL 巡检：worker 串行，队列里有任务时不插队（下次再扫）。
        if config.ttl_poll_seconds > 0 {
            if let Some(worker) = state.worker.clone() {
                let every = config.ttl_poll_seconds.max(5);
                tokio::spawn(async move {
                    let mut ticker = tokio::time::interval(Duration::from_secs(every));
                    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                    loop {
                        ticker.tick().await;
                        if worker.status().queue_depth > 0 {
                            continue;
                        }
                        match worker
                            .request_with_timeout("pool_ttl", json!({}), Duration::from_secs(5))
                            .await
                        {
                            Ok(value) => {
                                let unloaded = value
                                    .get("unloaded")
                                    .and_then(serde_json::Value::as_array)
                                    .cloned()
                                    .unwrap_or_default();
                                if !unloaded.is_empty() {
                                    tracing::info!(?unloaded, "TTL 到期卸载");
                                }
                            }
                            Err(err) => tracing::debug!(error = %err, "TTL 巡检失败"),
                        }
                    }
                });
            }
        }
    } else {
        tracing::warn!("未找到可用的 Python 解释器，worker 不会启动");
    }
    let app = whiten_backend::api::router(state.clone());

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("无法监听 {addr_text}"))?;
    let local = listener.local_addr()?;
    tracing::info!(
        "whiten-server v{} 监听 http://{}（root={}）",
        whiten_backend::VERSION,
        local,
        state.config.root.display()
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    for worker in shutdown_workers {
        worker.shutdown().await;
    }
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("收到退出信号，停止服务");
}

