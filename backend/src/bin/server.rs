//! whiten-server：仅监听本机的 HTTP 服务。

use anyhow::Context;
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

    // worker 起不来不影响服务本身：/health 会如实报 degraded，模型能力缺席。
    if let Some(spawn) = SpawnConfig::from_config(&config) {
        match Worker::start(spawn).await {
            Ok(worker) => {
                state = state.attach_worker(worker.clone());
                let status = worker.status();
                tracing::info!(?status.state, device = ?status.device, "worker 已就绪");
            }
            Err(err) => tracing::error!(error = %err, "worker 启动失败，服务以降级模式运行"),
        }
    } else {
        tracing::warn!("未找到可用的 Python 解释器，worker 不会启动");
    }

    let shutdown_worker = state.worker.clone();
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

    if let Some(worker) = shutdown_worker {
        worker.shutdown().await;
    }
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("收到退出信号，停止服务");
}

