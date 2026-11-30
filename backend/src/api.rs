//! HTTP 路由。仅监听 127.0.0.1，请求体只传路径与参数，不传图片字节。
//!
//! 阶段 2 已接上 worker：`/health` 反映 worker 真实状态，`/pool` 直通常驻池。
//! 图像相关的端点仍返回 501，按 PLAN 第 10 节顺序推进。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

use crate::config::{Config, RestorePolicy};
use crate::error::{AppError, AppResult};
use crate::guard::{
    clamp_for_op, clamp_strength, validate_curve, FaceSelector, Op, PathGuard, Region,
};
use crate::memory::{Memory, RecordReq};
use crate::session::{probe_dimensions, Session, SessionStore};
use crate::weights::WeightsStatus;
use crate::worker::{Worker, WorkerState, WorkerStatus};

/// 请求体上限 1MB：只传路径和参数，图片永远走文件。
pub const MAX_BODY_BYTES: usize = 1024 * 1024;
/// `/health` 里取池状态最多等这么久，不能让健康检查被大请求拖死。
const POOL_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    pub sessions: Arc<SessionStore>,
    pub guard: Arc<PathGuard>,
    pub worker: Option<Worker>,
    /// QC / diff / fingerprint 的独立快通道。没有它（或关掉）时退回模型 worker。
    pub fast_worker: Option<Worker>,
    pub memory: Arc<Memory>,
    /// 外部权重的自动下载状态；`AppState::new` 默认不托管，服务端启动时挂上。
    pub weights: Arc<Mutex<WeightsStatus>>,
}

impl AppState {
    pub fn new(config: Config) -> AppResult<Self> {
        let guard = PathGuard::new(
            &config.root,
            &config.samples_dir,
            &config.sessions_dir,
            &config.renders_dir,
        );
        let memory = Memory::open(config.memory_dir.clone())?;
        Ok(Self {
            config: Arc::new(config),
            sessions: Arc::new(SessionStore::new()),
            guard: Arc::new(guard),
            worker: None,
            fast_worker: None,
            memory: Arc::new(memory),
            weights: Arc::new(Mutex::new(WeightsStatus::unmanaged())),
        })
    }

    /// 服务端启动时挂上权重状态；测试里不调用，保持“永远不拦”的旧行为。
    pub fn attach_weights(mut self, weights: Arc<Mutex<WeightsStatus>>) -> Self {
        self.weights = weights;
        self
    }

    pub fn weights_status(&self) -> WeightsStatus {
        self.weights
            .lock()
            .expect("weights mutex poisoned")
            .clone()
            .refreshed(self.config.root.as_path())
    }

    pub fn attach_worker(mut self, worker: Worker) -> Self {
        self.worker = Some(worker);
        self
    }

    /// 挂上 QC 快通道。它不预热模型，只跑 numpy/cv2 的确定性检查。
    pub fn attach_fast_worker(mut self, worker: Worker) -> Self {
        self.fast_worker = Some(worker);
        self
    }

    /// 确定性检查（QC / diff / 指纹）该走哪个进程：优先快通道。
    ///
    /// 单进程 worker 是串行 JSONL：一次 4 分钟的超分会把 `/qc` 一起堵住。
    /// PLAN 7.3 要求 QC 不排模型队列，所以这里必须分开。
    pub fn qc_worker(&self) -> Option<&Worker> {
        self.fast_worker.as_ref().or(self.worker.as_ref())
    }

    pub fn worker_status(&self) -> WorkerStatus {
        match &self.worker {
            Some(worker) => worker.status(),
            None => WorkerStatus::absent(),
        }
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/session", post(create_session))
        .route("/session/{id}", get(session_detail))
        .route("/session/{id}/undo", post(undo))
        .route("/pool", get(pool_status))
        .route("/pool/release", post(pool_release))
        .route("/pool/pin", post(pool_pin))
        .route("/memory/hints", get(memory_hints))
        .route("/memory/record", post(memory_record))
        .route("/memory/stats", get(memory_stats))
        .route("/memory/rollback", post(memory_rollback))
        // 以下端点已在计划中定义，实现顺序见 PLAN 第 10 节。
        .route("/upscale", post(upscale))
        .route("/retouch", post(retouch))
        .route("/analyze", post(analyze))
        .route("/whiten", post(whiten))
        .route("/parse", post(parse_parts))
        .route("/ground", post(pending))
        .route("/op", post(apply_op))
        .route("/restore", post(restore_face))
        .route("/oneclick", post(oneclick))
        .route("/export", post(export_current))
        .route("/diff", post(diff_two))
        .route("/identity", post(identity_pair))
        .route("/metrics/{id}", get(metrics))
        .route("/preview/{id}", get(preview_current))
        .route("/qc/{id}", get(session_qc))
        .route("/crop/{id}", get(crop_current))
        .layer(RequestBodyLimitLayer::new(MAX_BODY_BYTES))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

#[derive(Debug, Serialize)]
struct HealthBody {
    /// 服务整体：loading 期间仍可收请求，但变更类操作会失败。
    state: &'static str,
    version: &'static str,
    worker: WorkerStatus,
    device: Option<String>,
    restore_policy: &'static str,
    models: Vec<Value>,
    /// 三个外部权重的自动下载状态：ready / downloading / failed / disabled。
    weights: WeightsStatus,
    sessions: usize,
    loopback_only: bool,
}

async fn health(State(state): State<AppState>) -> Json<HealthBody> {
    let worker = state.worker_status();
    let overall = match worker.state {
        WorkerState::Loading => "loading",
        WorkerState::Degraded => "degraded",
        WorkerState::Ready | WorkerState::Absent => "ready",
    };
    let models = match pool_snapshot(&state).await {
        Some(pool) => pool
            .get("models")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        None => Vec::new(),
    };

    Json(HealthBody {
        state: overall,
        version: crate::VERSION,
        device: worker.device.clone(),
        worker,
        restore_policy: state.config.restore_policy.as_str(),
        models,
        weights: state.weights_status(),
        sessions: state.sessions.len(),
        loopback_only: state.config.is_loopback(),
    })
}

async fn pool_snapshot(state: &AppState) -> Option<Value> {
    let worker = state.worker.as_ref()?;
    // 这两个数在 Rust 侧就有，**不依赖** worker 回包——worker 正忙时反而最需要它们。
    let queue_depth = worker.status().queue_depth;
    let fast = state
        .fast_worker
        .as_ref()
        .map(|w| json!(w.status().state))
        .unwrap_or(Value::Null);

    let mut snapshot = match worker
        .request_with_timeout("pool_status", json!({}), POOL_PROBE_TIMEOUT)
        .await
    {
        Ok(value) => value,
        Err(_) => json!({
            "stale": true,
            "note": "worker 正忙，池快照取不到；队列深度与快通道状态仍然准确",
            "models": [],
            "hot": [],
        }),
    };
    snapshot["queue_depth"] = json!(queue_depth);
    snapshot["fast_worker"] = fast;
    Some(snapshot)
}

async fn pool_status(State(state): State<AppState>) -> AppResult<Json<Value>> {
    match pool_snapshot(&state).await {
        Some(pool) => Ok(Json(pool)),
        None => Err(AppError::worker(
            "worker_unavailable",
            "worker 未就绪，常驻池状态不可用",
            Some("看 /health 的 worker.state".into()),
        )),
    }
}

#[derive(Debug, Deserialize)]
struct PoolReleaseReq {
    model: String,
}

async fn pool_release(
    State(state): State<AppState>,
    Json(req): Json<PoolReleaseReq>,
) -> AppResult<Json<Value>> {
    let worker = state.worker.as_ref().ok_or_else(|| {
        AppError::worker("worker_unavailable", "worker 未就绪", None)
    })?;
    let result = worker
        .request("release", json!({ "model": req.model }))
        .await?;
    Ok(Json(result))
}

#[derive(Debug, Deserialize)]
struct PoolPinReq {
    model: String,
    #[serde(default = "default_true")]
    pinned: bool,
}

fn default_true() -> bool {
    true
}

async fn pool_pin(
    State(state): State<AppState>,
    Json(req): Json<PoolPinReq>,
) -> AppResult<Json<Value>> {
    let worker = state.worker.as_ref().ok_or_else(|| {
        AppError::worker("worker_unavailable", "worker 未就绪", None)
    })?;
    let result = worker
        .request(
            "pool_pin",
            json!({ "model": req.model, "pinned": req.pinned }),
        )
        .await?;
    Ok(Json(result))
}

#[derive(Debug, Deserialize)]
struct CreateSessionReq {
    /// 必须是 `samples/`、`sessions/`、`renders/` 之一里的路径。
    input: String,
}

async fn create_session(
    State(state): State<AppState>,
    Json(req): Json<CreateSessionReq>,
) -> AppResult<(StatusCode, Json<Value>)> {
    let input = state.guard.resolve_existing(&req.input)?;
    let (width, height) = probe_dimensions(&input)?;

    let session = Session::create(&state.config, &input, width, height)?;
    session.save_meta()?;
    let view = session.to_json();
    let id = session.id;
    state.sessions.insert(session);

    tracing::info!(%id, input = %input.display(), width, height, "会话已创建");
    Ok((StatusCode::CREATED, Json(view)))
}

async fn session_detail(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Json<Value>> {
    let session = state.sessions.get(&id)?;
    let guard = session.lock().expect("session mutex poisoned");
    Ok(Json(guard.to_json()))
}

async fn undo(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Json<Value>> {
    let session = state.sessions.get(&id)?;
    // undo 也改指针，必须和变更类请求排同一把锁；任务跑着时直接 409，
    // 不然 undo 会先成功、随后 commit 又把指针推回去。
    let op_lock = {
        let guard = session.lock().expect("session mutex poisoned");
        guard.op_lock()
    };
    let _permit = op_lock
        .try_lock()
        .map_err(|_| AppError::conflict("有任务正在执行，稍后再回退"))?;
    let mut guard = session.lock().expect("session mutex poisoned");
    let current = guard.undo()?;
    guard.save_meta()?;
    let mut view = guard.to_json();
    view["undone_to"] = json!(current.display().to_string());
    tracing::info!(%id, to = %current.display(), "会话已回退");
    Ok(Json(view))
}

#[derive(Debug, Deserialize)]
struct HintsQuery {
    /// 图片路径（必须在白名单内），用来算指纹
    #[serde(default)]
    input: Option<String>,
    /// 当前要做的算子，会作为 `op_xxx` 标签参与匹配
    #[serde(default)]
    op: Option<String>,
    /// 额外的条件标签，逗号分隔（例如 `oversmooth_fail,face_area_lt_3pct`）
    #[serde(default)]
    tags: Option<String>,
}

async fn memory_hints(
    State(state): State<AppState>,
    Query(query): Query<HintsQuery>,
) -> AppResult<Json<Value>> {
    let mut tags: Vec<String> = query
        .tags
        .as_deref()
        .map(|raw| {
            raw.split(',')
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect()
        })
        .unwrap_or_default();

    if let Some(op) = query.op.as_deref() {
        tags.push(format!("op_{}", op.trim().to_ascii_lowercase()));
    }

    // 指纹靠 worker 算：worker 不在或不支持时降级为纯标签匹配，不阻断。
    let mut phash = None;
    if let Some(input) = query.input.as_deref() {
        let path = state.guard.resolve_existing(input)?;
        if let Some(worker) = state.qc_worker() {
            match worker
                .request_with_timeout(
                    "fingerprint",
                    json!({ "input": path.display().to_string() }),
                    Duration::from_secs(10),
                )
                .await
            {
                Ok(value) => {
                    phash = value
                        .get("phash")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                }
                Err(err) => tracing::warn!(error = %err, "计算指纹失败，退化为标签匹配"),
            }
        }
    }

    let response = state.memory.hints(phash.as_deref(), &tags)?;
    Ok(Json(serde_json::to_value(response)?))
}

async fn memory_record(
    State(state): State<AppState>,
    Json(req): Json<RecordReq>,
) -> AppResult<Json<Value>> {
    let outcome = state.memory.record(req)?;
    Ok(Json(serde_json::to_value(outcome)?))
}

async fn memory_stats(State(state): State<AppState>) -> AppResult<Json<Value>> {
    Ok(Json(state.memory.stats()?))
}

#[derive(Debug, Deserialize)]
struct RollbackReq {
    id: String,
}

async fn memory_rollback(
    State(state): State<AppState>,
    Json(req): Json<RollbackReq>,
) -> AppResult<Json<Value>> {
    Ok(Json(state.memory.rollback(&req.id)?))
}

#[derive(Debug, Deserialize)]
struct UpscaleReq {
    image_id: String,
    #[serde(default)]
    target_long_side: Option<u32>,
    #[serde(default)]
    tile: Option<u32>,
    #[serde(default)]
    overlap: Option<u32>,
}

/// 4x 超分。每会话 1 次；失败时撤掉刚登记的产物，指针退回。
async fn upscale(
    State(state): State<AppState>,
    Json(req): Json<UpscaleReq>,
) -> AppResult<Json<Value>> {
    let worker = state
        .worker
        .as_ref()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法超分", None))?
        .clone();
    let session = state.sessions.get(&req.image_id)?;

    // 同一会话的变更必须串行：先拿操作锁，再做配额与登记，最后才等 worker。
    let op = {
        let guard = session.lock().expect("session mutex poisoned");
        guard.op_lock()
    };
    let _permit = op.lock().await;

    let pending = crate::session::PendingArtifact::new(session.clone());
    let (input, output) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_upscale()?;
        let input = guard.current_path();
        let artifact = guard.begin_artifact("upscale", 0, 0, Some("4x 超分".to_string()))?;
        (input, artifact.work_path().to_path_buf())
    };

    let mut params = json!({
        "input": input.display().to_string(),
        "output": output.display().to_string(),
    });
    if let Some(v) = req.target_long_side {
        params["target_long_side"] = json!(v);
    }
    if let Some(v) = req.tile {
        params["tile"] = json!(v);
    }
    if let Some(v) = req.overlap {
        params["overlap"] = json!(v);
    }

    match worker.request("upscale", params).await {
        Ok(mut result) => {
            let width = result.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
            let height = result.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
            let view = {
                let mut guard = session.lock().expect("session mutex poisoned");
                guard.finish_artifact(width, height);
                if let Some(tiles) = result.get("tiles") {
                    guard.set_boundaries(tiles.clone());
                }
                guard.commit_artifact();
                // worker 写的是临时文件；提交后告诉调用方真实产物路径。
                result["output"] = json!(guard.current_path().display().to_string());
                guard.save_meta()?;
                guard.to_json()
            };
            pending.commit();
            tracing::info!(%width, %height, "超分完成");
            Ok(Json(json!({ "session": view, "result": result })))
        }
        Err(err) => {
            let mut guard = session.lock().expect("session mutex poisoned");
            guard.quota.refund_upscale();
            guard.discard_staging();
            let _ = guard.save_meta();
            Err(err)
        }
    }
}

#[derive(Debug, Deserialize)]
struct AnalyzeReq {
    image_id: String,
    /// 不传就自动检测（YuNet）
    #[serde(default)]
    faces: Option<Value>,
}

/// 门禁：跑 analyze 并把结论记进会话，后续变更类操作会看它。
async fn analyze(
    State(state): State<AppState>,
    Json(req): Json<AnalyzeReq>,
) -> AppResult<Json<Value>> {
    let worker = state
        .worker
        .as_ref()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法分析", None))?
        .clone();
    let session = state.sessions.get(&req.image_id)?;
    let result = analyze_current(&worker, &session, req.faces.clone()).await?;
    Ok(Json(result))
}

/// 对当前产物跑一次门禁分析并写回会话。
///
/// `oneclick` 也走这里：它必须先知道 gate 结论，否则磨皮/美白可能在"该拒绝"的图上
/// 跑完整条链路。
async fn analyze_current(
    worker: &Worker,
    session: &Arc<Mutex<Session>>,
    faces_given: Option<Value>,
) -> AppResult<Value> {
    let image = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_check()?;
        guard.current_path()
    };

    let faces = match faces_given {
        Some(value) => value,
        None => worker
            .request("detect", json!({ "input": image.display().to_string() }))
            .await?
            .get("faces")
            .cloned()
            .unwrap_or_else(|| json!([])),
    };
    let face_count = faces.as_array().map(|a| a.len()).unwrap_or(0);

    let result = worker
        .request(
            "analyze",
            json!({
                "input": image.display().to_string(),
                "faces": faces.clone(),
            }),
        )
        .await?;

    let verdict = match result.get("verdict").and_then(Value::as_str).unwrap_or("warn") {
        "pass" => crate::session::GateVerdict::Pass,
        "reject" => crate::session::GateVerdict::Reject,
        _ => crate::session::GateVerdict::Warn,
    };
    let warnings: Vec<String> = result
        .get("warnings")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.faces = face_count;
        guard.faces_data = Some(faces.clone());
        guard.gate = Some(crate::session::GateReport { verdict, warnings });
        guard.save_meta()?;
    }

    Ok(result)
}

#[derive(Debug, Deserialize)]
struct RetouchReq {
    image_id: String,
    /// 0~1，服务端会钳制
    #[serde(default)]
    degree: Option<f64>,
    /// 不给就让 worker 自己检测（当前是 YuNet，阶段 10 换 RetinaFace）
    #[serde(default)]
    faces: Option<Value>,
}

/// 磨皮。门禁 reject 时不出图；产出只改人脸 ROI。
async fn retouch(
    State(state): State<AppState>,
    Json(req): Json<RetouchReq>,
) -> AppResult<Json<Value>> {
    let worker = state
        .worker
        .as_ref()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法磨皮", None))?
        .clone();
    let session = state.sessions.get(&req.image_id)?;
    let degree = clamp_strength(req.degree.unwrap_or(0.7));

    let op = {
        let guard = session.lock().expect("session mutex poisoned");
        guard.op_lock()
    };
    let _permit = op.lock().await;

    let pending = crate::session::PendingArtifact::new(session.clone());
    let (input, output, mask_path) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        // 门禁在动手之前拦：reject 的图不让改，省得改完再回滚。
        if guard.gate_view().verdict == crate::session::GateVerdict::Reject {
            return Err(AppError::GateRejected {
                message: "人脸门禁未通过，拒绝磨皮".to_string(),
                hint: Some(guard.gate_view().warnings.join("；")),
            });
        }
        guard.quota.spend_change(Op::Smooth)?;
        let input = guard.current_path();
        let artifact = guard.begin_artifact("retouch", 0, 0, Some(format!("磨皮 degree={degree}")))?;
        let mask = guard.mask_work_path(&artifact, "skin");
        (input, artifact.work_path().to_path_buf(), mask)
    };

    let mut params = json!({
        "input": input.display().to_string(),
        "output": output.display().to_string(),
        "degree": degree,
        "mask": mask_path.display().to_string(),
    });
    if let Some(faces) = &req.faces {
        params["faces"] = faces.clone();
    }

    match worker.request("retouch", params).await {
        Ok(mut result) => {
            let width = result.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
            let height = result.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
            let faces = result.get("faces").and_then(Value::as_u64).unwrap_or(0) as usize;
            let view = {
                let mut guard = session.lock().expect("session mutex poisoned");
                guard.finish_artifact(width, height);
                guard.set_mask(mask_path.clone());
                if faces > 0 {
                    guard.faces = faces;
                }
                if let Some(given) = &req.faces {
                    guard.faces_data = Some(given.clone());
                }
                guard.commit_artifact();
                result["output"] = json!(guard.current_path().display().to_string());
                guard.save_meta()?;
                guard.to_json()
            };
            pending.commit();
            tracing::info!(%width, %height, faces, "磨皮完成");
            Ok(Json(json!({ "session": view, "result": result })))
        }
        Err(err) => {
            // 显式回滚一次，随后守卫 drop 时发现没有产物可撤，是安全的空操作。
            let mut guard = session.lock().expect("session mutex poisoned");
            guard.quota.refund_change(Op::Smooth);
            guard.discard_staging();
            let _ = guard.save_meta();
            drop(guard);
            Err(err)
        }
    }
}

/// 变更类算子成功后自动跑一次 QC，把数字随响应返回。
///
/// 与 oneclick 不同：这里**只报告不阻断**。调色类算子（比如 temperature）本来
/// 就可能让 `color_shift` 超阈值，那是用户的意图，不是失败。
async fn auto_qc(
    worker: &Worker,
    output: &std::path::Path,
    reference: &std::path::Path,
    mask: &std::path::Path,
    faces: Option<Value>,
) -> Option<Value> {
    auto_qc_with_boundaries(worker, output, Some(reference), Some(mask), faces, None).await
}

/// 同 `auto_qc`，但可以不带 mask（超分就是全图）或带上 tile 网格（接缝检查要用）。
async fn auto_qc_with_boundaries(
    worker: &Worker,
    output: &std::path::Path,
    reference: Option<&std::path::Path>,
    mask: Option<&std::path::Path>,
    faces: Option<Value>,
    boundaries: Option<Value>,
) -> Option<Value> {
    // 参照可以缺席：超分产物尺寸变了，拿旧图当参照只会让 size_match 误报 fail。
    let mut params = json!({
        "input": output.display().to_string(),
        "ref": reference.map(|r| r.display().to_string()),
        "mask": mask.map(|m| m.display().to_string()),
    });
    if let Some(faces) = faces {
        params["faces"] = faces;
    }
    if let Some(boundaries) = boundaries {
        params["boundaries"] = boundaries;
    }
    match worker.request("qc", params).await {
        Ok(value) => Some(value),
        Err(err) => {
            tracing::warn!(error = %err, "算子成功但自动 QC 失败，响应里不带 qc");
            None
        }
    }
}

#[derive(Debug, Deserialize)]
struct WhitenReq {
    image_id: String,
    /// 0~1，服务端钳制；默认 0.35（阶段 6 确认值）
    #[serde(default)]
    strength: Option<f64>,
    #[serde(default)]
    region: Option<String>,
    #[serde(default)]
    face: Option<String>,
    /// 不给就让 worker 自己检测（YuNet）
    #[serde(default)]
    faces: Option<Value>,
}

/// 美白匀肤。门禁 reject 时不出图；产出附 `plaster_face` 等 QC 结论。
async fn whiten(State(state): State<AppState>, Json(req): Json<WhitenReq>) -> AppResult<Json<Value>> {
    let worker = state
        .worker
        .as_ref()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法美白", None))?
        .clone();
    let session = state.sessions.get(&req.image_id)?;
    let strength = clamp_strength(req.strength.unwrap_or(Op::Whiten.default_strength()));
    let region = Region::parse(req.region.as_deref().unwrap_or("skin"))?;
    let face_raw = req.face.clone().unwrap_or_else(|| "auto".into());
    FaceSelector::parse(&face_raw)?;

    let op = {
        let guard = session.lock().expect("session mutex poisoned");
        guard.op_lock()
    };
    let _permit = op.lock().await;

    let pending = crate::session::PendingArtifact::new(session.clone());
    let (input, output, mask_path) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.ensure_op_allowed(Op::Whiten, region)?;
        guard.quota.spend_change(Op::Whiten)?;
        let input = guard.current_path();
        let artifact = guard.begin_artifact(
            "whiten",
            0,
            0,
            Some(format!("美白 strength={strength:.2} region={}", region.as_str())),
        )?;
        let mask = guard.mask_work_path(&artifact, "skin");
        (input, artifact.work_path().to_path_buf(), mask)
    };

    let mut params = json!({
        "input": input.display().to_string(),
        "output": output.display().to_string(),
        "strength": strength,
        "region": region.as_str(),
        "face": face_raw,
        "mask": mask_path.display().to_string(),
    });
    if let Some(faces) = &req.faces {
        params["faces"] = faces.clone();
    }

    match worker.request("whiten", params).await {
        Ok(mut result) => {
            let faces = result.get("faces").cloned();
            let qc_worker = state.qc_worker().cloned().unwrap_or_else(|| worker.clone());
            if let Some(qc) = auto_qc(&qc_worker, &output, &input, &mask_path, faces).await {
                result["qc"] = qc.clone();
                let mut guard = session.lock().expect("session mutex poisoned");
                let target = guard.staging_artifact().map(|a| a.id);
                guard.attach_qc(target, qc);
            }
            let width = result.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
            let height = result.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
            let view = {
                let mut guard = session.lock().expect("session mutex poisoned");
                guard.finish_artifact(width, height);
                guard.set_mask(mask_path.clone());
                if let Some(arr) = result.get("faces").and_then(Value::as_array) {
                    if !arr.is_empty() {
                        guard.faces_data = result.get("faces").cloned();
                        guard.faces = arr.len();
                    }
                }
                guard.commit_artifact();
                result["output"] = json!(guard.current_path().display().to_string());
                guard.save_meta()?;
                guard.to_json()
            };
            pending.commit();
            tracing::info!(%width, %height, strength, "美白完成");            Ok(Json(json!({ "session": view, "result": result })))
        }
        Err(err) => {
            let mut guard = session.lock().expect("session mutex poisoned");
            // 失败没有产物，这次尝试不该占变更额度。
            guard.quota.refund_change(Op::Whiten);
            guard.discard_staging();
            let _ = guard.save_meta();
            drop(guard);
            Err(err)
        }
    }
}

#[derive(Debug, Deserialize)]
struct OpReq {
    image_id: String,
    op: String,
    /// 0~1；色温/色调用 -1~1。不给就用该算子的默认值
    #[serde(default)]
    strength: Option<f64>,
    #[serde(default)]
    region: Option<String>,
    #[serde(default)]
    face: Option<String>,
    /// 仅 curve：最多 8 个控制点，x 严格递增
    #[serde(default)]
    curve: Option<Vec<[f64; 2]>>,
    /// 仅 hsl：hue / width / shift
    #[serde(default)]
    options: Option<Value>,
    #[serde(default)]
    faces: Option<Value>,
}

/// 局部算子统一入口：影调 / 色彩 / 质感。
async fn apply_op(
    State(state): State<AppState>,
    Json(req): Json<OpReq>,
) -> AppResult<Json<Value>> {
    let worker = state
        .worker
        .as_ref()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法执行算子", None))?
        .clone();
    let session = state.sessions.get(&req.image_id)?;

    let op = Op::parse(&req.op)?;
    if !op.implemented() {
        return Err(AppError::unimplemented(format!(
            "算子 {} 属于后续阶段，尚未实现",
            op.as_str()
        )));
    }
    let default_region = match op {
        Op::Whiten => "skin",
        Op::TeethWhiten => "teeth",
        Op::EyeBrighten => "eye_white",
        _ => "all",
    };
    let region = Region::parse(req.region.as_deref().unwrap_or(default_region))?;
    // 牙齿/眼白的区域不能换：换了就等于把整张图一起美白。
    if op == Op::TeethWhiten && region != Region::Teeth {
        return Err(AppError::bad_request_hint(
            "teeth_whiten 只能作用于 region=teeth",
            "区域由 FaceMesh 内唇多边形生成，不能换成 all/skin",
        ));
    }
    if op == Op::EyeBrighten && region != Region::EyeWhite {
        return Err(AppError::bad_request_hint(
            "eye_brighten 只能作用于 region=eye_white",
            "区域由 FaceMesh 眼睑轮廓 + 虹膜环生成",
        ));
    }
    let face_raw = req.face.clone().unwrap_or_else(|| "auto".into());
    FaceSelector::parse(&face_raw)?;
    let strength = clamp_for_op(op, req.strength.unwrap_or_else(|| op.default_strength()));

    if let Some(points) = &req.curve {
        if op != Op::Curve {
            return Err(AppError::bad_request(
                "curve 控制点只能用于 curve 算子",
            ));
        }
        let pairs: Vec<(f64, f64)> = points.iter().map(|p| (p[0], p[1])).collect();
        validate_curve(&pairs)?;
    }
    if let Some(options) = &req.options {
        if !options.is_object() {
            return Err(AppError::bad_request_hint(
                "options 必须是对象",
                "例如 {\"hue\":20,\"width\":60,\"shift\":8}",
            ));
        }
    }

    let op_lock = {
        let guard = session.lock().expect("session mutex poisoned");
        guard.op_lock()
    };
    let _permit = op_lock.lock().await;

    let pending = crate::session::PendingArtifact::new(session.clone());
    let (input, output, mask_path) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.ensure_op_allowed(op, region)?;
        guard.quota.spend_change(op)?;
        let input = guard.current_path();
        let artifact = guard.begin_artifact(
            op.as_str(),
            0,
            0,
            Some(format!(
                "{} strength={strength:.2} region={}",
                op.as_str(),
                region.as_str()
            )),
        )?;
        let mask = guard.mask_work_path(&artifact, op.as_str());
        (input, artifact.work_path().to_path_buf(), mask)
    };

    let mut params = json!({
        "op": op.as_str(),
        "input": input.display().to_string(),
        "output": output.display().to_string(),
        "strength": strength,
        "region": region.as_str(),
        "face": face_raw,
        "mask": mask_path.display().to_string(),
    });
    if let Some(curve) = &req.curve {
        params["curve"] = json!(curve);
    }
    if let Some(options) = &req.options {
        params["options"] = options.clone();
    }
    if let Some(faces) = &req.faces {
        params["faces"] = faces.clone();
    }

    match worker.request("op", params).await {
        Ok(mut result) => {
            let faces = result.get("faces").cloned();
            let qc_worker = state.qc_worker().cloned().unwrap_or_else(|| worker.clone());
            if let Some(qc) = auto_qc(&qc_worker, &output, &input, &mask_path, faces).await {
                result["qc"] = qc.clone();
                let mut guard = session.lock().expect("session mutex poisoned");
                let target = guard.staging_artifact().map(|a| a.id);
                guard.attach_qc(target, qc);
            }
            let width = result.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
            let height = result.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
            let view = {
                let mut guard = session.lock().expect("session mutex poisoned");
                guard.finish_artifact(width, height);
                guard.set_mask(mask_path.clone());
                if let Some(arr) = result.get("faces").and_then(Value::as_array) {
                    if !arr.is_empty() {
                        guard.faces_data = result.get("faces").cloned();
                        guard.faces = arr.len();
                    }
                }
                guard.commit_artifact();
                result["output"] = json!(guard.current_path().display().to_string());
                guard.save_meta()?;
                guard.to_json()
            };
            pending.commit();
            tracing::info!(op = op.as_str(), %width, %height, strength, "算子完成");
            Ok(Json(json!({ "session": view, "result": result })))
        }
        Err(err) => {
            let mut guard = session.lock().expect("session mutex poisoned");
            guard.quota.refund_change(op);
            guard.discard_staging();
            let _ = guard.save_meta();
            drop(guard);
            Err(err)
        }
    }
}

#[derive(Debug, Deserialize)]
struct RestoreReq {
    image_id: String,
    /// 必填：agent 当时凭什么决定要修（写进 meta.json 的产物 reason）。
    reason: String,
    /// 0~1，默认 0.8；服务端钳制。
    #[serde(default)]
    strength: Option<f64>,
    /// 不给就让 worker 自己检测（YuNet）
    #[serde(default)]
    faces: Option<Value>,
}

/// 人脸修复（GPEN）。唯一有预置条件的变更类端点：
///
/// 1. `RESTORE_POLICY=off` 直接 403 `restore_disabled`；
/// 2. 必须先有可用的身份参照（原图 vs 当前链头），否则 422；
/// 3. gate 为 reject 或没有人脸时拒绝；
/// 4. 每会话 1 次，且必须带 reason；
/// 5. 修复后强制跑 identity，**不过就丢暂存产物、指针原地不动**。
async fn restore_face(
    State(state): State<AppState>,
    Json(req): Json<RestoreReq>,
) -> AppResult<Json<Value>> {
    if state.config.restore_policy == RestorePolicy::Off {
        return Err(AppError::RestoreDisabled {
            message: "人脸修复已被 RESTORE_POLICY=off 禁用".into(),
        });
    }
    let reason = req.reason.trim().to_string();
    if reason.is_empty() {
        return Err(AppError::bad_request_hint(
            "restore 必须带一句 reason",
            "例如 \"用户说人脸糊，想修复\"；reason 会写进 meta.json",
        ));
    }

    let worker = state.worker.as_ref().ok_or_else(|| {
        AppError::worker("worker_unavailable", "worker 未就绪，无法做修复", None)
    })?.clone();
    let session = state.sessions.get(&req.image_id)?;

    // 同一会话的变更必须串行，且串行范围覆盖身份预检、修复、复检与提交。
    let op_lock = {
        let guard = session.lock().expect("session mutex poisoned");
        guard.op_lock()
    };
    let _permit = op_lock.lock().await;

    let (input, original, faces_data) = {
        let guard = session.lock().expect("session mutex poisoned");
        if guard.faces == 0 {
            return Err(AppError::GateRejected {
                message: "当前会话没有检测到人脸，不能做修复".into(),
                hint: Some("先 POST /analyze 确认人脸，再决定要不要修".into()),
            });
        }
        if guard.gate_view().verdict == crate::session::GateVerdict::Reject {
            return Err(AppError::GateRejected {
                message: "人脸门禁未通过（reject），拒绝做生成式修复".into(),
                hint: Some(guard.gate_view().warnings.join("；")),
            });
        }
        (
            guard.current_path(),
            guard.original.clone(),
            guard.faces_data.clone(),
        )
    };

    // GPEN 权重没就绪就别往下走：不扣配额、不做无意义的身份预检。
    // 首次启动的后台下载期间这里是 503 + 进度；只有下载失败才给手动步骤。
    if let Some(err) = state.weights_status().gate_error("gpen") {
        return Err(err);
    }

    // 前置身份参照：原图 vs 当前链头。不可对齐 = 没有结论，不能开修。
    let pre = worker
        .request(
            "identity",
            json!({
                "a": original.display().to_string(),
                "b": input.display().to_string(),
            }),
        )
        .await?;
    if pre.get("aligned").and_then(Value::as_bool) != Some(true) {
        let why = pre
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        return Err(AppError::worker(
            "identity_unavailable",
            format!("身份参照不可用（{why}），修了也无法核对是不是同一个人"),
            Some("换一张正脸、清晰的照片；侧脸/遮挡不做生成式修复".into()),
        ));
    }
    if pre.get("pass").and_then(Value::as_bool) != Some(true) {
        return Err(AppError::worker(
            "identity_drift",
            format!(
                "当前产物与原图的身份余弦只有 {}，先回退到身份一致的版本",
                pre.get("cosine").map(|v| v.to_string()).unwrap_or_else(|| "?".into())
            ),
            Some("undo 回到上一个产物后再试".into()),
        ));
    }

    let strength = crate::guard::clamp_strength(req.strength.unwrap_or(0.8));
    let pending = crate::session::PendingArtifact::new(session.clone());
    let (input, output, mask_path) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_restore()?;
        let input = guard.current_path();
        let artifact = guard.begin_artifact(
            "restore",
            0,
            0,
            Some(format!("GPEN strength={strength:.2} reason={reason}")),
        )?;
        let mask = guard.mask_work_path(&artifact, "restore");
        (input, artifact.work_path().to_path_buf(), mask)
    };

    let mut params = json!({
        "input": input.display().to_string(),
        "output": output.display().to_string(),
        "mask": mask_path.display().to_string(),
        "strength": strength,
    });
    if let Some(faces) = &req.faces {
        params["faces"] = faces.clone();
    }

    match worker.request("restore", params).await {
        Ok(mut result) => {
            // 强制复检：拿**原图**当身份参照，比"相对上一版"更严。
            let post = worker
                .request(
                    "identity",
                    json!({
                        "a": original.display().to_string(),
                        "b": output.display().to_string(),
                    }),
                )
                .await?;
            let qc_worker = state.qc_worker().cloned().unwrap_or_else(|| worker.clone());
            let qc = auto_qc(&qc_worker, &output, &input, &mask_path, faces_data).await;

            let identity_ok = post.get("aligned").and_then(Value::as_bool) == Some(true)
                && post.get("pass").and_then(Value::as_bool) == Some(true);
            let qc_ok = qc.as_ref().map(|q| !qc_blocks_restore(q)).unwrap_or(true);
            let applied = identity_ok && qc_ok;
            let rollback_reason = if applied {
                Value::Null
            } else if !identity_ok {
                json!("identity")
            } else {
                json!("qc")
            };

            let restore_meta = json!({
                "policy": state.config.restore_policy.as_str(),
                "reason": reason,
                "strength": strength,
                "applied": applied,
                "rolled_back": !applied,
                "rolled_back_reason": rollback_reason,
            });

            if !applied {
                // 失败不提交：暂存产物与 mask 一起删，指针留在上一张合格图。
                let session_view = {
                    let mut guard = session.lock().expect("session mutex poisoned");
                    guard.discard_staging();
                    guard.save_meta()?;
                    guard.to_json()
                };
                pending.commit();
                tracing::warn!(
                    reason = %reason,
                    "restore 复检未通过，已回退，指针未动"
                );
                return Ok(Json(json!({
                    "applied": false,
                    "rolled_back": true,
                    "session": session_view,
                    "result": result,
                    "identity": post,
                    "qc": qc,
                    "restore": restore_meta,
                })));
            }

            let width = result.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
            let height = result.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
            let session_view = {
                let mut guard = session.lock().expect("session mutex poisoned");
                guard.finish_artifact(width, height);
                guard.set_mask(mask_path);
                guard.commit_artifact();
                result["output"] = json!(guard.current_path().display().to_string());
                guard.save_meta()?;
                guard.to_json()
            };
            pending.commit();
            tracing::info!(%width, %height, strength, reason = %reason, "人脸修复完成");
            Ok(Json(json!({
                "applied": true,
                "rolled_back": false,
                "session": session_view,
                "result": result,
                "identity": post,
                "qc": qc,
                "restore": restore_meta,
            })))
        }
        Err(err) => {
            let mut guard = session.lock().expect("session mutex poisoned");
            guard.quota.refund_restore();
            guard.discard_staging();
            let _ = guard.save_meta();
            drop(guard);
            Err(err)
        }
    }
}

/// restore 的 QC 硬失败：ROI 外被改、或尺寸变了，都说明"只改人脸"没做到。
fn qc_blocks_restore(qc: &Value) -> bool {
    qc.get("checks")
        .and_then(Value::as_array)
        .map(|checks| {
            checks.iter().any(|check| {
                let name = check.get("name").and_then(Value::as_str).unwrap_or("");
                let status = check.get("status").and_then(Value::as_str).unwrap_or("");
                matches!(name, "roi_outside_identical" | "size_match") && status == "fail"
            })
        })
        .unwrap_or(false)
}

/// 对会话当前产物跑确定性 QC：参照上一版（或原图），肤色 mask 有就用。
async fn session_qc(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Json<Value>> {
    let worker = state
        .qc_worker()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法执行 QC", None))?
        .clone();
    let session = state.sessions.get(&id)?;

    // 锁必须在 await 之前释放：std Mutex 跨 await 在单线程 runtime 下会死锁。
    let (image, reference, mask, boundaries, faces, target) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_check()?;
        let current = guard.current_path();
        // 请求发出前记下产物身份：QC 跑完时用户可能已经 undo 或换了一版。
        let target = guard.current_artifact().map(|a| a.id);
        let boundaries = guard.current_boundaries();
        // 尺寸变了（例如超分）就**不传参照**：那些检查直接缺席，
        // 而不是拿图和自己比——那会静默报出"完美分数"，比误报更糟。
        let reference = if !guard.reference_is_comparable() {
            None
        } else {
            Some(guard.reference_path())
        };
        // mask 是"这一步"的派生物，跟着产物走；undo 会删掉更新的 mask。
        let mask = guard.current_mask();
        // 假面检查需要人脸框；会话里存着最近一次检测结果。
        let faces = guard.faces_data.clone();
        (current, reference, mask, boundaries, faces, target)
    };

    let result = worker
        .request(
            "qc",
            json!({
                "input": image.display().to_string(),
                "ref": reference.as_ref().map(|p| p.display().to_string()),
                "mask": mask.as_ref().map(|m| m.display().to_string()),
                "boundaries": boundaries,
                "faces": faces,
            }),
        )
        .await?;

    {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.attach_qc(target, result.clone());
        guard.save_meta()?;
    }

    Ok(Json(result))
}

#[derive(Debug, Deserialize)]
struct DiffReq {
    a: String,
    b: String,
    #[serde(default)]
    mask: Option<String>,
}

async fn diff_two(
    State(state): State<AppState>,
    Json(req): Json<DiffReq>,
) -> AppResult<Json<Value>> {
    let worker = state
        .qc_worker()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法比较", None))?
        .clone();
    let a = state.guard.resolve_existing(&req.a)?;
    let b = state.guard.resolve_existing(&req.b)?;
    let mask = match req.mask.as_deref() {
        Some(raw) => Some(state.guard.resolve_existing(raw)?),
        None => None,
    };

    let result = worker
        .request(
            "diff",
            json!({
                "a": a.display().to_string(),
                "b": b.display().to_string(),
                "mask": mask.map(|m| m.display().to_string()),
            }),
        )
        .await?;
    Ok(Json(result))
}

#[derive(Debug, Deserialize)]
struct IdentityReq {
    a: String,
    b: String,
}

/// 两图身份相似度。检查类端点：不产生产物、不移动指针。
///
/// 结论（cosine / pass / aligned）原样返回；`aligned:false` 表示**没有结论**，
/// 调用方不能当通过——这是 PLAN 第 11 节对侧脸/遮挡的要求。
async fn identity_pair(
    State(state): State<AppState>,
    Json(req): Json<IdentityReq>,
) -> AppResult<Json<Value>> {
    let worker = state.worker.as_ref().ok_or_else(|| {
        AppError::worker("worker_unavailable", "worker 未就绪，无法比对身份", None)
    })?;
    let a = state.guard.resolve_existing(&req.a)?;
    let b = state.guard.resolve_existing(&req.b)?;

    let result = worker
        .request(
            "identity",
            json!({
                "a": a.display().to_string(),
                "b": b.display().to_string(),
            }),
        )
        .await?;
    let cosine = result.get("cosine").and_then(serde_json::Value::as_f64);
    let verdict = result
        .get("verdict")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("?");
    tracing::info!(
        a = %a.display(),
        b = %b.display(),
        cosine,
        verdict,
        "身份比对"
    );
    Ok(Json(result))
}

#[derive(Debug, Deserialize)]
struct ParseReq {
    image_id: String,
    /// 不传就返回默认部件集（skin/face/eyes/brows/lips/teeth/hair/neck）
    #[serde(default)]
    parts: Option<Vec<String>>,
}

/// 人脸部件定位：合并 19 类得到部件 mask，返回路径与覆盖率。
///
/// 不产生产物、不移动指针——它是"看这张图在哪"，可以反复调用，只算检查额度。
async fn parse_parts(
    State(state): State<AppState>,
    Json(req): Json<ParseReq>,
) -> AppResult<Json<Value>> {
    let worker = state
        .worker
        .as_ref()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法定位部件", None))?
        .clone();
    let session = state.sessions.get(&req.image_id)?;
    let (image, mask_dir) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_check()?;
        (guard.current_path(), guard.masks_dir())
    };

    let mut params = json!({
        "input": image.display().to_string(),
        "mask_dir": mask_dir.display().to_string(),
    });
    if let Some(parts) = &req.parts {
        params["parts"] = json!(parts);
    }
    let result = worker.request("parse", params).await?;
    Ok(Json(result))
}

#[derive(Debug, Deserialize)]
struct OneclickReq {
    image_id: String,
    /// 磨皮强度 0~1，默认 0.7
    #[serde(default)]
    degree: Option<f64>,
    /// 美白强度 0~1，默认 0.35
    #[serde(default)]
    strength: Option<f64>,
    /// 长边小于它才自动超分；0 表示不超分。默认 1024
    #[serde(default)]
    upscale_below: Option<u32>,
}

/// 一步的结果：产物、QC 与耗时。
struct StageOutcome {
    qc: Option<Value>,
    passed: bool,
    ignored: Vec<String>,
    width: u32,
    height: u32,
    sec: f64,
}

/// QC 是否通过。`ignored` 里的检查项不参与判定（但原始结果仍会返回）。
fn qc_passed(qc: Option<&Value>, ignored: &[&str]) -> bool {
    let Some(qc) = qc else {
        // QC 本身跑不起来不阻断：产物已经生成，让调用方看到"没有 QC 结论"。
        return true;
    };
    if let Some(checks) = qc.get("checks").and_then(Value::as_array) {
        return !checks.iter().any(|check| {
            let name = check.get("name").and_then(Value::as_str).unwrap_or_default();
            check.get("status").and_then(Value::as_str) == Some("fail")
                && !ignored.contains(&name)
        });
    }
    qc.get("pass").and_then(Value::as_bool).unwrap_or(true)
}

/// 暂存式跑一步：**QC 通过才提交**，不通过就撤回暂存，指针停在上一版。
async fn run_staged(
    worker: &Worker,
    qc_worker: &Worker,
    session: &Arc<Mutex<Session>>,
    kind: &str,
    method: &str,
    mut params: Value,
    reason: String,
) -> AppResult<StageOutcome> {
    let started = std::time::Instant::now();
    let (input, output, mask_path) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        let input = guard.current_path();
        let artifact = guard.begin_artifact(kind, 0, 0, Some(reason))?;
        let mask = guard.mask_work_path(&artifact, kind);
        (input, artifact.work_path().to_path_buf(), mask)
    };
    params["input"] = json!(input.display().to_string());
    params["output"] = json!(output.display().to_string());
    // 超分是全图操作，没有区域 mask；其余步骤都要把自己的 mask 交给 QC 判 ROI。
    let uses_mask = method != "upscale";
    if uses_mask {
        params["mask"] = json!(mask_path.display().to_string());
    }

    let result = worker.request(method, params).await?;
    // retouch 的 `faces` 是数量（int），只有数组才是 QC 能用的 bbox/关键点。
    let faces = result
        .get("faces")
        .filter(|v| v.is_array())
        .cloned();
    let boundaries = result.get("tiles").cloned();
    let qc = auto_qc_with_boundaries(
        qc_worker,
        &output,
        // 超分改了尺寸：不给参照，让 size_match 这类检查直接缺席（同 /qc 的规则）。
        if uses_mask { Some(input.as_path()) } else { None },
        uses_mask.then_some(mask_path.as_path()),
        faces,
        boundaries.clone(),
    )
    .await;
    // 超分改了分辨率：clipping 是"图上高光/暗部截断的绝对比例"，和原图不可比，
    // 否则一张亮背景的图每次超分都会 fail（实测 0.5% 阈值就是这么挂的）。
    let ignored: &[&str] = if uses_mask { &[] } else { &["clipping"] };
    let passed = qc_passed(qc.as_ref(), ignored);
    let width = result.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
    let height = result.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;

    {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.finish_artifact(width, height);
        if passed {
            if let Some(qc) = qc.as_ref() {
                let target = guard.staging_artifact().map(|a| a.id);
                guard.attach_qc(target, qc.clone());
            }
            if uses_mask {
                guard.set_mask(mask_path.clone());
            }
            if let Some(tiles) = boundaries {
                guard.set_boundaries(tiles);
            }
            if let Some(arr) = result.get("faces").and_then(Value::as_array) {
                if !arr.is_empty() {
                    guard.faces_data = result.get("faces").cloned();
                    guard.faces = arr.len();
                }
            }
            guard.commit_artifact();
        } else {
            guard.discard_staging();
        }
        guard.save_meta()?;
    }

    Ok(StageOutcome {
        qc,
        passed,
        ignored: ignored.iter().map(|s| s.to_string()).collect(),
        width,
        height,
        sec: started.elapsed().as_secs_f64(),
    })
}

/// 确定性一键精修：分析/门禁 → 超分（按需）→ 磨皮 → 美白 → 逐步 QC。
///
/// 每一步都"先暂存、QC 通过才提交"，任一步 QC 不过就停下，会话停在上一张
/// 合格的图；不通过的那一步产物直接丢弃，不留半成品。
async fn oneclick(
    State(state): State<AppState>,
    Json(req): Json<OneclickReq>,
) -> AppResult<Json<Value>> {
    let worker = state
        .worker
        .as_ref()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法一键精修", None))?
        .clone();
    let session = state.sessions.get(&req.image_id)?;
    let qc_worker = state.qc_worker().cloned().unwrap_or_else(|| worker.clone());

    let op_lock = {
        let guard = session.lock().expect("session mutex poisoned");
        guard.op_lock()
    };
    let _permit = op_lock.lock().await;

    // 1) 门禁：没分析过就先分析。reject 直接拒绝，别把整条链路跑道底。
    let need_analyze = {
        let guard = session.lock().expect("session mutex poisoned");
        guard.gate.is_none() || guard.faces == 0
    };
    if need_analyze {
        analyze_current(&worker, &session, None).await?;
    }
    let gate = {
        let guard = session.lock().expect("session mutex poisoned");
        guard.gate_view()
    };
    if gate.verdict == crate::session::GateVerdict::Reject {
        return Err(AppError::GateRejected {
            message: "人脸门禁未通过，拒绝一键精修".into(),
            hint: Some(gate.warnings.join("；")),
        });
    }

    // 2) 配额：整条链路算一次变更。
    {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_oneclick()?;
    }

    let degree = clamp_strength(req.degree.unwrap_or(0.7));
    let strength = clamp_strength(req.strength.unwrap_or(0.35));
    let upscale_below = req.upscale_below.unwrap_or(1024);
    let (long_side, faces_data) = {
        let guard = session.lock().expect("session mutex poisoned");
        let (w, h) = guard.current_dims();
        (w.max(h), guard.faces_data.clone())
    };

    let mut plan: Vec<(&str, &str, Value, String)> = Vec::new();
    let mut upscale_allowed = false;
    if upscale_below > 0 && long_side < upscale_below {
        match {
            let mut guard = session.lock().expect("session mutex poisoned");
            guard.quota.spend_upscale_slot()
        } {
            Ok(()) => {
                upscale_allowed = true;
                plan.push((
                    "upscale",
                    "upscale",
                    json!({ "target_long_side": 2048 }),
                    "一键精修：超分".to_string(),
                ));
            }
            Err(err) => {
                // 超分额度用完不该拖垮一键：跳过它，继续磨皮/美白。
                tracing::warn!(error = %err, "一键精修的自动超分被跳过");
            }
        }
    }

    let mut retouch_params = json!({ "degree": degree });
    let mut whiten_params = json!({ "strength": strength, "region": "skin" });
    if let Some(faces) = &faces_data {
        retouch_params["faces"] = faces.clone();
        whiten_params["faces"] = faces.clone();
    }
    plan.push((
        "retouch",
        "retouch",
        retouch_params,
        format!("一键精修：磨皮 degree={degree:.2}"),
    ));
    plan.push((
        "whiten",
        "whiten",
        whiten_params,
        format!("一键精修：美白 strength={strength:.2}"),
    ));

    let mut steps: Vec<Value> = Vec::new();
    let mut stopped: Option<Value> = None;
    let mut committed = 0usize;

    for (kind, method, params, reason) in plan {
        match run_staged(&worker, &qc_worker, &session, kind, method, params, reason).await {
            Ok(outcome) => {
                if outcome.passed {
                    committed += 1;
                }
                let suggest = outcome
                    .qc
                    .as_ref()
                    .and_then(|v| v.get("suggest"))
                    .cloned()
                    .unwrap_or(Value::Null);
                steps.push(json!({
                    "step": kind,
                    "pass": outcome.passed,
                    "ignored": outcome.ignored,
                    "sec": round3(outcome.sec),
                    "width": outcome.width,
                    "height": outcome.height,
                    "qc": outcome.qc,
                }));
                if !outcome.passed {
                    // 这一步已撤回暂存，会话仍停在上一个合格产物。
                    if kind == "upscale" {
                        let mut guard = session.lock().expect("session mutex poisoned");
                        guard.quota.refund_upscale_slot();
                    }
                    stopped = Some(json!({ "step": kind, "suggest": suggest }));
                    break;
                }
            }
            Err(err) => {
                let mut guard = session.lock().expect("session mutex poisoned");
                if committed == 0 {
                    guard.quota.refund_oneclick();
                }
                if upscale_allowed && kind == "upscale" {
                    guard.quota.refund_upscale_slot();
                }
                let _ = guard.save_meta();
                drop(guard);
                return Err(err);
            }
        }
    }

    let view = {
        let guard = session.lock().expect("session mutex poisoned");
        guard.save_meta()?;
        guard.to_json()
    };
    if stopped.is_none() && committed == 0 {
        // 一步都没跑成（理论上只会在超分被跳过且后面全失败时出现）。
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.refund_oneclick();
        let _ = guard.save_meta();
    }

    tracing::info!(
        steps = steps.len(),
        committed,
        stopped = stopped.is_some(),
        "一键精修结束"
    );
    Ok(Json(json!({
        "session": view,
        "pass": stopped.is_none(),
        "steps": steps,
        "stopped": stopped,
        "gate": gate,
        "params": { "degree": degree, "strength": strength, "upscale_below": upscale_below },
    })))
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// 当前产物的质量画像：MUSIQ 可用就给参考分，否则降级为手工分（带原因）。
///
/// 检查类端点：不占变更配额，只占检查额度（PLAN 5.2）。
async fn metrics(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Json<Value>> {
    let worker = state
        .worker
        .as_ref()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法评估质量", None))?
        .clone();
    let session = state.sessions.get(&id)?;

    let (image, faces) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_check()?;
        (guard.current_path(), guard.faces_data.clone())
    };

    let mut params = json!({ "input": image.display().to_string() });
    if let Some(faces) = faces {
        params["faces"] = faces;
    }
    let quality = worker.request("quality", params).await?;
    Ok(Json(json!({
        "image_id": id,
        "image": image.display().to_string(),
        "quality": quality,
    })))
}

/// 计划内但尚未实现：明确 501，而不是 404。
#[derive(Debug, Deserialize)]
struct PreviewQuery {
    #[serde(default)]
    max_side: Option<u32>,
}

/// 整图预览（长边 1024 的 JPEG）。检查类，不产生产物。
async fn preview_current(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    Query(query): Query<PreviewQuery>,
) -> AppResult<Json<Value>> {
    let worker = state
        .qc_worker()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法生成预览", None))?
        .clone();
    let session = state.sessions.get(&id)?;
    let max_side = query.max_side.unwrap_or(1024).clamp(64, 4096);
    let (image, crops, seq) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_check()?;
        (guard.current_path(), guard.crops_dir(), guard.pointer)
    };
    let output = crops.join(format!("preview_{seq:02}_{max_side}.jpg"));
    let result = worker
        .request(
            "preview",
            json!({
                "input": image.display().to_string(),
                "output": output.display().to_string(),
                "max_side": max_side,
            }),
        )
        .await?;
    Ok(Json(result))
}

#[derive(Debug, Deserialize)]
struct CropQuery {
    /// 第几张脸（按面积从大到小）。默认 0 = 主角。
    #[serde(default)]
    face: Option<usize>,
    /// 长边目标像素；0 = 保持原始像素（真正的 100% 裁片）
    #[serde(default)]
    size: Option<u32>,
    #[serde(default)]
    margin: Option<f64>,
}

/// 100% 局部裁片：VLM 自检只看这个，不看整图缩放。
async fn crop_current(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    Query(query): Query<CropQuery>,
) -> AppResult<Json<Value>> {
    let worker = state
        .qc_worker()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法生成裁片", None))?
        .clone();
    let session = state.sessions.get(&id)?;
    let index = query.face.unwrap_or(0);
    let size = query.size.unwrap_or(512).min(4096);
    let margin = query.margin.unwrap_or(0.35).clamp(0.0, 1.5);
    let (image, crops, seq, faces) = {
        let guard = session.lock().expect("session mutex poisoned");
        (
            guard.current_path(),
            guard.crops_dir(),
            guard.pointer,
            guard.faces_data.clone(),
        )
    };
    let faces = faces
        .and_then(|v| v.as_array().cloned())
        .ok_or_else(|| {
            AppError::worker(
                "no_face",
                "会话里还没有人脸框，无法裁片",
                Some("先 POST /analyze 检测人脸".into()),
            )
        })?;
    let face = faces.get(index).ok_or_else(|| {
        AppError::bad_request_hint(
            format!("face={index} 超出范围（本图检测到 {} 张脸）", faces.len()),
            "face 从 0 开始，0 是面积最大的那张",
        )
    })?;
    let bbox = face
        .get("bbox")
        .and_then(Value::as_array)
        .ok_or_else(|| AppError::bad_request("人脸框缺少 bbox"))?;
    // 参数校验通过才扣检查额度：写错 face 不该消耗 60 次里的 1 次。
    {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_check()?;
    }

    let output = crops.join(format!("face{index}_{seq:02}_{size}.png"));
    let result = worker
        .request(
            "crop",
            json!({
                "input": image.display().to_string(),
                "output": output.display().to_string(),
                "box": bbox,
                "margin": margin,
                "size": size,
            }),
        )
        .await?;
    Ok(Json(result))
}

#[derive(Debug, Deserialize)]
struct ExportReq {
    image_id: String,
    /// QC 有 fail 时仍然导出（identity 不过不能靠它绕过）
    #[serde(default)]
    force: bool,
}

/// 导出当前产物到 `renders/`。
///
/// 硬规则（PLAN 8.4）：identity 必须过；QC 有 fail 时要求 `force=true`。
/// 导出不改会话、不动指针，也不占变更配额。
async fn export_current(
    State(state): State<AppState>,
    Json(req): Json<ExportReq>,
) -> AppResult<Json<Value>> {
    let worker = state.worker.as_ref().ok_or_else(|| {
        AppError::worker("worker_unavailable", "worker 未就绪，无法校验身份", None)
    })?.clone();
    let session = state.sessions.get(&req.image_id)?;

    let (current, original, pointer, faces, kind, stored_qc) = {
        let guard = session.lock().expect("session mutex poisoned");
        (
            guard.current_path(),
            guard.original.clone(),
            guard.pointer,
            guard.faces,
            guard
                .current_artifact()
                .map(|a| a.kind.clone())
                .unwrap_or_else(|| "original".to_string()),
            guard
                .current_artifact()
                .and_then(|a| a.qc.clone())
                .or_else(|| guard.last_qc.clone()),
        )
    };

    // 身份：有人脸就必须能证明"还是同一个人"。degraded 也算不过。
    let identity = if faces > 0 {
        Some(
            worker
                .request(
                    "identity",
                    json!({
                        "a": original.display().to_string(),
                        "b": current.display().to_string(),
                    }),
                )
                .await?,
        )
    } else {
        None
    };
    if let Some(id) = &identity {
        let aligned = id.get("aligned").and_then(Value::as_bool) == Some(true);
        let passed = id.get("pass").and_then(Value::as_bool) == Some(true);
        if !aligned || !passed {
            let cosine = id
                .get("cosine")
                .map(|v| v.to_string())
                .unwrap_or_else(|| "null".into());
            return Err(AppError::worker(
                "identity_failed",
                format!("当前产物没有通过身份复核（cosine={cosine}），不能导出"),
                Some("回退到身份一致的版本，或先处理侧脸/遮挡".into()),
            ));
        }
    }

    // QC：优先用产物自己的结论；没有就现跑一次（不传参照，避免尺寸/ROI 误报）。
    let qc = match stored_qc {
        Some(qc) => Some(qc),
        None => {
            let qc_worker = state.qc_worker().cloned().unwrap_or_else(|| worker.clone());
            auto_qc_with_boundaries(
                &qc_worker,
                &current,
                None,
                None,
                None,
                None,
            )
            .await
        }
    };
    if !req.force {
        if let Some(qc) = &qc {
            if qc.get("pass").and_then(Value::as_bool) == Some(false) {
                let failed: Vec<String> = qc
                    .get("checks")
                    .and_then(Value::as_array)
                    .map(|checks| {
                        checks
                            .iter()
                            .filter(|c| c.get("status").and_then(Value::as_str) == Some("fail"))
                            .filter_map(|c| c.get("name").and_then(Value::as_str))
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                return Err(AppError::worker(
                    "qc_failed",
                    format!("QC 未通过：{}", failed.join("、")),
                    Some("确认要导出就带 force=true；否则先按 suggest 修正".into()),
                ));
            }
        }
    }

    let short_id = session.lock().expect("session mutex poisoned").id.to_string();
    let short_id = &short_id[..8.min(short_id.len())];
    let target = state
        .config
        .renders_dir
        .join(format!("{short_id}_{pointer:02}_{kind}.png"));
    std::fs::create_dir_all(&state.config.renders_dir)?;
    std::fs::copy(&current, &target)?;
    let (width, height) = session.lock().expect("session mutex poisoned").current_dims();
    tracing::info!(path = %target.display(), pointer, forced = req.force, "导出产物");
    Ok(Json(json!({
        "path": target.display().to_string(),
        "pointer": pointer,
        "kind": kind,
        "width": width,
        "height": height,
        "identity": identity,
        "qc": qc,
        "forced": req.force,
    })))
}

async fn pending() -> AppResult<Json<Value>> {
    Err(AppError::unimplemented(
        "该端点属于后续阶段，尚未实现（见 PLAN 第 10 节）",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> (tempfile::TempDir, AppState) {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config::from_root(dir.path()).unwrap();
        cfg.ensure_dirs().unwrap();
        let state = AppState::new(cfg).unwrap();
        (dir, state)
    }

    #[test]
    fn body_limit_is_one_megabyte() {
        assert_eq!(MAX_BODY_BYTES, 1024 * 1024);
    }

    #[test]
    fn state_without_worker_reports_absent() {
        let (_dir, st) = state();
        assert!(st.sessions.is_empty());
        assert_eq!(st.worker_status().state, WorkerState::Absent);
        assert!(st.config.samples_dir.is_dir());
    }
}
