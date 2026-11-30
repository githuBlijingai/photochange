//! HTTP 路由。仅监听 127.0.0.1，请求体只传路径与参数，不传图片字节。
//!
//! 阶段 2 已接上 worker：`/health` 反映 worker 真实状态，`/pool` 直通常驻池。
//! 图像相关的端点仍返回 501，按 PLAN 第 10 节顺序推进。

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

use crate::config::Config;
use crate::error::{AppError, AppResult};
use crate::guard::{
    clamp_for_op, clamp_strength, validate_curve, FaceSelector, Op, PathGuard, Region,
};
use crate::memory::{Memory, RecordReq};
use crate::session::{probe_dimensions, Session, SessionStore};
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
    pub memory: Arc<Memory>,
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
            memory: Arc::new(memory),
        })
    }

    pub fn attach_worker(mut self, worker: Worker) -> Self {
        self.worker = Some(worker);
        self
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
        .route("/parse", post(pending))
        .route("/ground", post(pending))
        .route("/op", post(apply_op))
        .route("/restore", post(pending))
        .route("/oneclick", post(pending))
        .route("/export", post(pending))
        .route("/diff", post(diff_two))
        .route("/identity", post(pending))
        .route("/metrics/{id}", get(pending))
        .route("/preview/{id}", get(pending))
        .route("/qc/{id}", get(session_qc))
        .route("/crop/{id}", get(pending))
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
        sessions: state.sessions.len(),
        loopback_only: state.config.is_loopback(),
    })
}

async fn pool_snapshot(state: &AppState) -> Option<Value> {
    let worker = state.worker.as_ref()?;
    worker
        .request_with_timeout("pool_status", json!({}), POOL_PROBE_TIMEOUT)
        .await
        .ok()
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
        if let Some(worker) = state.worker.as_ref() {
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
        (input, artifact.path)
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
        Ok(result) => {
            let width = result.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
            let height = result.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
            let view = {
                let mut guard = session.lock().expect("session mutex poisoned");
                guard.finish_artifact(width, height);
                if let Some(tiles) = result.get("tiles") {
                    guard.set_boundaries(tiles.clone());
                }
                guard.commit_artifact();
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
    let image = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_check()?;
        guard.current_path()
    };

    let faces = match &req.faces {
        Some(value) => value.clone(),
        None => worker
            .request(
                "detect",
                json!({ "input": image.display().to_string() }),
            )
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

    Ok(Json(result))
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
        let mask = guard
            .masks_dir()
            .join(format!("{:02}_skin.png", artifact.seq));
        (input, artifact.path, mask)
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
        Ok(result) => {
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
    let mut params = json!({
        "input": output.display().to_string(),
        "ref": reference.display().to_string(),
        "mask": mask.display().to_string(),
    });
    if let Some(faces) = faces {
        params["faces"] = faces;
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
        let mask = guard
            .masks_dir()
            .join(format!("{:02}_skin.png", artifact.seq));
        (input, artifact.path, mask)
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
            if let Some(qc) = auto_qc(&worker, &output, &input, &mask_path, faces).await {
                result["qc"] = qc.clone();
                let mut guard = session.lock().expect("session mutex poisoned");
                guard.attach_qc(qc);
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
        let mask = guard
            .masks_dir()
            .join(format!("{:02}_{}.png", artifact.seq, op.as_str()));
        (input, artifact.path, mask)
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
            if let Some(qc) = auto_qc(&worker, &output, &input, &mask_path, faces).await {
                result["qc"] = qc.clone();
                let mut guard = session.lock().expect("session mutex poisoned");
                guard.attach_qc(qc);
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

/// 对会话当前产物跑确定性 QC：参照上一版（或原图），肤色 mask 有就用。
async fn session_qc(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Json<Value>> {
    let worker = state
        .worker
        .as_ref()
        .ok_or_else(|| AppError::worker("worker_unavailable", "worker 未就绪，无法执行 QC", None))?
        .clone();
    let session = state.sessions.get(&id)?;

    // 锁必须在 await 之前释放：std Mutex 跨 await 在单线程 runtime 下会死锁。
    let (image, reference, mask, boundaries, faces) = {
        let mut guard = session.lock().expect("session mutex poisoned");
        guard.quota.spend_check()?;
        let current = guard.current_path();
        let boundaries = guard.current_boundaries();
        // 尺寸变了（例如超分）就**不传参照**：那些检查直接缺席，
        // 而不是拿图和自己比——那会静默报出"完美分数"，比误报更糟。
        let reference = if !guard.reference_is_comparable() {
            None
        } else if guard.pointer > 1 {
            Some(guard.artifacts[guard.pointer - 2].path.clone())
        } else {
            Some(guard.original.clone())
        };
        // mask 是"这一步"的派生物，跟着产物走；undo 会删掉更新的 mask。
        let mask = guard.current_mask();
        // 假面检查需要人脸框；会话里存着最近一次检测结果。
        let faces = guard.faces_data.clone();
        (current, reference, mask, boundaries, faces)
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
        guard.attach_qc(result.clone());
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
        .worker
        .as_ref()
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

/// 计划内但尚未实现：明确 501，而不是 404。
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
