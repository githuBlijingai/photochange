//! HTTP 层端到端：真的起点 worker、真的走 axum 路由。
//!
//! 阶段 8 的 `/parse` 与 `/oneclick` 光测 worker 方法不够——"QC 不过就停、
//! 指针不动"是 **Rust 侧的编排行为**，必须从 HTTP 这一层看。

use std::path::{Path, PathBuf};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;
use whiten_backend::api::{router, AppState};
use whiten_backend::config::{Config, RestorePolicy};
use whiten_backend::worker::{SpawnConfig, Worker};

fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("backend 应该在项目根下")
        .to_path_buf()
}

fn find_python(root: &Path) -> Option<PathBuf> {
    let candidate = root.join(".venv").join("bin").join("python");
    if candidate.is_file() {
        return Some(candidate);
    }
    let win = root.join(".venv").join("Scripts").join("python.exe");
    if win.is_file() {
        return Some(win);
    }
    None
}

/// 临时 root：把样例图拷进去，会话与产物都落在 tempdir，不污染项目。
fn prepare_root() -> Option<(tempfile::TempDir, PathBuf)> {
    let root = project_root();
    let sample = root.join("samples").join("face_test.jpg");
    if !sample.exists() {
        eprintln!("跳过：找不到 samples/face_test.jpg");
        return None;
    }
    let dir = tempfile::tempdir().unwrap();
    let samples = dir.path().join("samples");
    std::fs::create_dir_all(&samples).unwrap();
    std::fs::copy(&sample, samples.join("face_test.jpg")).unwrap();
    std::fs::copy(
        root.join("samples").join("face_test_warm.jpg"),
        samples.join("face_test_warm.jpg"),
    )
    .unwrap();
    // 没有人脸的图，用来测 gate reject 路径（YuNet 在它上面检测不到脸）。
    std::fs::copy(
        root.join("samples").join("sr_in_512.png"),
        samples.join("noface.png"),
    )
    .unwrap();
    // 这张图在 strength=1.0 时美白 QC 会真的 fail（color_shift 9.88、plaster 7.43），
    // 用来验证"QC 不过就停"的链路。
    std::fs::copy(
        root.join("samples").join("smile_cc0.jpg"),
        samples.join("smile.png"),
    )
    .unwrap();
    Some((dir, samples))
}

async fn setup() -> Option<(tempfile::TempDir, AppState)> {
    setup_with(None, Vec::new()).await
}

/// 定制配置的测试入口：`policy` 覆盖 RESTORE_POLICY，`extra` 追加 worker 环境变量。
async fn setup_with(
    policy: Option<RestorePolicy>,
    extra: Vec<(&str, &str)>,
) -> Option<(tempfile::TempDir, AppState)> {
    let (dir, _samples) = prepare_root()?;
    let root = project_root();
    let python = find_python(&root)?;
    let mut cfg = Config::from_root(dir.path()).expect("配置应能装配");
    if let Some(policy) = policy {
        cfg.restore_policy = policy;
    }
    cfg.ensure_dirs().expect("目录应能创建");
    let mut env = vec![("WHITEN_WARMUP".to_string(), "off".to_string())];
    env.extend(extra.into_iter().map(|(k, v)| (k.to_string(), v.to_string())));
    let worker = Worker::start(SpawnConfig {
        python,
        root: dir.path().to_path_buf(),
        worker_dir: root.join("worker"),
        models_dir: root.join("models"),
        device: "cpu".to_string(),
        extra_env: env,
    })
    .await
    .expect("worker 应能启动");
    // QC 快通道：第二个 worker，不预热模型。阶段 9 之后 QC 都走它。
    let fast = Worker::start(SpawnConfig {
        python: find_python(&project_root())?,
        root: dir.path().to_path_buf(),
        worker_dir: project_root().join("worker"),
        models_dir: project_root().join("models"),
        device: "cpu".to_string(),
        extra_env: vec![("WHITEN_WARMUP".to_string(), "off".to_string())],
    })
    .await
    .expect("QC 快通道应能启动");
    let state = AppState::new(cfg)
        .expect("状态应能装配")
        .attach_worker(worker)
        .attach_fast_worker(fast);
    Some((dir, state))
}

async fn call(state: &AppState, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = router(state.clone()).oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let value: Value = serde_json::from_slice(&bytes).unwrap_or_else(|_| {
        json!({ "raw": String::from_utf8_lossy(&bytes).to_string() })
    });
    (status, value)
}

/// 两个 worker 都要关，否则测试进程退出前会留下子进程。
async fn shutdown_all(state: &AppState) {
    if let Some(fast) = state.fast_worker.clone() {
        fast.shutdown().await;
    }
    if let Some(model) = state.worker.clone() {
        model.shutdown().await;
    }
}

async fn new_session(state: &AppState, name: &str) -> String {
    let (status, body) = call(
        state,
        "POST",
        "/session",
        json!({ "input": format!("samples/{name}") }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    body["image_id"].as_str().expect("应有 image_id").to_string()
}

#[tokio::test]
async fn parse_returns_part_masks_with_sane_coverage() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;

    let (status, body) = call(&state, "POST", "/parse", json!({ "image_id": id })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["width"], 512);

    let skin = &body["parts"]["skin"];
    let coverage = skin["coverage"].as_f64().unwrap();
    assert!(coverage > 0.02, "人脸图的皮肤覆盖率不该接近 0：{skin}");
    let path = skin["path"].as_str().unwrap();
    assert!(Path::new(path).exists(), "mask 文件必须落盘");

    // 五官落点：眼睛 mask 应该比整张图小得多，且落在人脸框内。
    let eyes = &body["parts"]["eyes"];
    assert!(eyes["coverage"].as_f64().unwrap() < 0.05, "{eyes}");
    assert!(body["labels"]["skin"].as_f64().unwrap() > 0.01);

    shutdown_all(&state).await;
}

#[tokio::test]
async fn parse_rejects_unknown_part() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;
    let (status, body) = call(
        &state,
        "POST",
        "/parse",
        json!({ "image_id": id, "parts": ["nope"] }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "bad_request");

    shutdown_all(&state).await;
}

#[tokio::test]
async fn oneclick_commits_each_verified_step() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;

    let (status, body) = call(
        &state,
        "POST",
        "/oneclick",
        json!({ "image_id": id, "upscale_below": 0 }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["pass"], true, "{body}");
    assert!(body["stopped"].is_null());

    let steps = body["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 2, "不超分时应只有磨皮 + 美白：{body}");
    assert_eq!(steps[0]["step"], "retouch");
    assert_eq!(steps[1]["step"], "whiten");
    for step in steps {
        assert_eq!(step["pass"], true, "{step}");
        assert!(step["qc"]["checks"].is_array(), "每步都要带 QC 证据");
    }

    let session = &body["session"];
    assert_eq!(session["pointer"], 2);
    let kinds: Vec<&str> = session["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, vec!["retouch", "whiten"]);
    assert!(session["artifacts"][1]["mask"].is_string());

    // 配额：整条链路只算 1 次变更。
    assert_eq!(session["quota"]["changes_used"], 1, "{session}");

    // 最终产物能过 /qc。
    let (qc_status, qc) = call(&state, "GET", &format!("/qc/{id}"), json!({})).await;
    assert_eq!(qc_status, StatusCode::OK, "{qc}");
    assert_eq!(qc["pass"], true, "{qc}");

    shutdown_all(&state).await;
}

#[tokio::test]
async fn oneclick_gate_reject_touches_nothing() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "noface.png").await;

    let (status, body) = call(&state, "POST", "/oneclick", json!({ "image_id": id })).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(body["error"]["code"], "gate_rejected", "{body}");

    let (_, session) = call(&state, "GET", &format!("/session/{id}"), json!({})).await;
    assert_eq!(session["pointer"], 0, "被拒绝时指针不动");
    assert_eq!(session["artifacts"].as_array().unwrap().len(), 0);
    assert_eq!(session["quota"]["changes_used"], 0, "拒绝不该扣变更额度");

    shutdown_all(&state).await;
}

#[tokio::test]
async fn oneclick_stops_at_first_failing_qc_and_keeps_previous_state() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "smile.png").await;

    // strength=1.0 在这张图上会让美白 QC 真的 fail（color_shift / plaster_face），
    // 正是"任一项 fail 就停"要覆盖的场景。
    let (status, body) = call(
        &state,
        "POST",
        "/oneclick",
        json!({ "image_id": id, "degree": 1.0, "strength": 1.0, "upscale_below": 0 }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["pass"], false, "{body}");
    assert_eq!(body["stopped"]["step"], "whiten", "{body}");
    assert_eq!(body["stopped"]["suggest"]["op"], "whiten", "{body}");

    let steps = body["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 2, "磨皮通过，美白失败后必须停：{body}");
    assert_eq!(steps[0]["pass"], true);
    assert_eq!(steps[1]["pass"], false);

    // 失败的那一步已经撤回：指针停在磨皮产物上，产物列表只有 1 个。
    let session = &body["session"];
    assert_eq!(session["pointer"], 1, "{session}");
    let artifacts = session["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 1);
    assert_eq!(artifacts[0]["kind"], "retouch");

    // 整条链路只扣 1 次变更，失败不额外惩罚。
    assert_eq!(session["quota"]["changes_used"], 1, "{session}");

    // 失败的产物文件不能留在 artifacts 目录里。
    let dir = session["artifacts"][0]["path"].as_str().unwrap().to_string();
    let artifacts_dir = Path::new(&dir).parent().unwrap();
    let names: Vec<String> = std::fs::read_dir(artifacts_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(names, vec!["01_retouch.png".to_string()], "{names:?}");

    shutdown_all(&state).await;
}

#[tokio::test]
async fn qc_fast_path_is_not_blocked_by_the_model_queue() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;

    // 占住模型 worker 3 秒；这段时间里 /qc 必须还能立刻返回。
    let model = state.worker.clone().expect("应有模型 worker");
    let sleeper = tokio::spawn(async move {
        model
            .request("_selftest_sleep", json!({ "ms": 3000 }))
            .await
    });
    tokio::time::sleep(std::time::Duration::from_millis(400)).await;

    let (_, pool) = call(&state, "GET", "/pool", json!({})).await;
    assert!(
        pool["queue_depth"].as_u64().unwrap_or(0) >= 1,
        "队列深度应如实反映被占住的请求：{pool}"
    );
    assert_eq!(pool["fast_worker"], "ready", "{pool}");

    let started = std::time::Instant::now();
    let (status, body) = call(&state, "GET", &format!("/qc/{id}"), json!({})).await;
    let elapsed = started.elapsed();
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "QC 被模型队列堵住了：{elapsed:?}（快通道没生效）"
    );

    let _ = sleeper.await;
    shutdown_all(&state).await;
}

#[tokio::test]
async fn pool_reports_queue_depth_and_fast_worker() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let (status, pool) = call(&state, "GET", "/pool", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{pool}");
    assert_eq!(pool["queue_depth"], 0);
    assert_eq!(pool["fast_worker"], "ready");
    assert!(pool["stats"]["loads"].is_number(), "{pool}");
    shutdown_all(&state).await;
}

#[tokio::test]
async fn analyze_wires_facelandmark_pose_into_the_gate() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;

    let (status, body) = call(&state, "POST", "/analyze", json!({ "image_id": id })).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let checks = body["checks"].as_array().expect("gate 必须带 checks");
    let pose = checks
        .iter()
        .find(|c| c["name"] == "pose")
        .expect("应有 pose 检查");
    assert_ne!(pose["status"], "skipped", "FaceMesh 在时应算出真实姿态：{pose}");
    assert!(pose["value"]["yaw"].is_number(), "{pose}");
    assert!(pose["value"]["roll"].is_number(), "{pose}");

    let eye = checks
        .iter()
        .find(|c| c["name"] == "eye_open")
        .expect("应有眼开合检查");
    assert!(eye["value"].is_number(), "{eye}");
    assert_eq!(body["landmarks"]["points"], 478, "{body}");

    shutdown_all(&state).await;
}

#[tokio::test]
async fn identity_measures_same_person_and_degrades_without_face() {
    let Some((dir, state)) = setup().await else {
        return;
    };
    let samples = dir.path().join("samples");
    let a = samples.join("face_test.jpg").display().to_string();
    let b = samples.join("face_test_warm.jpg").display().to_string();

    // 同一人、不同调色：高余弦、pass。
    let (status, body) = call(&state, "POST", "/identity", json!({ "a": a, "b": b })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["verdict"], "pass", "{body}");
    assert_eq!(body["aligned"], true, "{body}");
    assert_eq!(body["threshold"], 0.72, "{body}");
    assert!(
        body["cosine"].as_f64().expect("应有 cosine") >= 0.8,
        "{body}"
    );

    // 不同人：低余弦、fail。
    let other = samples.join("smile.png").display().to_string();
    let (status, body) = call(&state, "POST", "/identity", json!({ "a": a, "b": other })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["verdict"], "fail", "{body}");
    assert!(
        body["cosine"].as_f64().expect("应有 cosine") < 0.5,
        "{body}"
    );

    // 检测不到脸：aligned:false、cosine:null，绝不能当通过。
    let noface = samples.join("noface.png").display().to_string();
    let (status, body) = call(&state, "POST", "/identity", json!({ "a": a, "b": noface })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["verdict"], "degraded", "{body}");
    assert_eq!(body["aligned"], false, "{body}");
    assert_eq!(body["pass"], false, "{body}");
    assert!(body["cosine"].is_null(), "{body}");
    assert_eq!(body["reason"], "no_face", "{body}");

    // 路径白名单仍然生效。
    let (status, _) = call(
        &state,
        "POST",
        "/identity",
        json!({ "a": "/etc/passwd", "b": a }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // ArcFace 13MB、pinned：用过之后保持 hot，占的预算可见。
    let (_, pool) = call(&state, "GET", "/pool", json!({})).await;
    let arcface = pool["models"]
        .as_array()
        .expect("应有 models")
        .iter()
        .find(|m| m["name"] == "arcface")
        .expect("池里应有 arcface");
    assert_eq!(arcface["state"], "hot", "{pool}");
    assert_eq!(arcface["pinned"], true, "{pool}");
    assert_eq!(arcface["size_mb"], 13, "{pool}");
    assert!(pool["hot"].as_array().unwrap().len() <= 6, "{pool}");

    shutdown_all(&state).await;
}

#[tokio::test]
async fn restore_policy_off_returns_restore_disabled() {
    let Some((_dir, state)) = setup_with(Some(RestorePolicy::Off), Vec::new()).await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;
    let (status, body) = call(
        &state,
        "POST",
        "/restore",
        json!({ "image_id": id, "reason": "用户说脸糊" }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(body["error"]["code"], "restore_disabled", "{body}");
    shutdown_all(&state).await;
}

#[tokio::test]
async fn restore_requires_reason_and_face_gate() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;
    let (status, body) = call(
        &state,
        "POST",
        "/restore",
        json!({ "image_id": id, "reason": "   " }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "bad_request", "{body}");

    // 没有人脸：门禁直接拒绝，不扣配额、不建产物。
    let noface = new_session(&state, "noface.png").await;
    let (status, body) = call(
        &state,
        "POST",
        "/restore",
        json!({ "image_id": noface, "reason": "试试" }),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(body["error"]["code"], "gate_rejected", "{body}");
    let (_, session) = call(&state, "GET", &format!("/session/{noface}"), json!({})).await;
    assert_eq!(session["quota"]["restores_used"], 0, "{session}");
    assert_eq!(session["artifacts"].as_array().unwrap().len(), 0, "{session}");
    shutdown_all(&state).await;
}

#[tokio::test]
async fn restore_rejects_gate_verdict_reject() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;
    // 传一张"人脸太小"的框，让 gate 给出 reject（真实路径：/analyze 接受上游检测结果）。
    let (_, gate) = call(
        &state,
        "POST",
        "/analyze",
        json!({ "image_id": id, "faces": [{ "bbox": [10, 10, 50, 50] }] }),
    )
    .await;
    assert_eq!(gate["verdict"], "reject", "{gate}");

    let (status, body) = call(
        &state,
        "POST",
        "/restore",
        json!({ "image_id": id, "reason": "想修" }),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(body["error"]["code"], "gate_rejected", "{body}");

    let (_, session) = call(&state, "GET", &format!("/session/{id}"), json!({})).await;
    assert_eq!(session["quota"]["restores_used"], 0, "{session}");
    assert_eq!(session["artifacts"].as_array().unwrap().len(), 0, "{session}");
    shutdown_all(&state).await;
}

fn has_gpen() -> bool {
    project_root()
        .join("models")
        .join("gpen")
        .join("pytorch_model.pt")
        .is_file()
}

#[tokio::test]
async fn restore_applies_with_identity_and_qc() {
    if !has_gpen() {
        eprintln!("跳过：找不到 models/gpen/pytorch_model.pt（271MB，不入库）");
        return;
    }
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;
    let (status, gate) = call(&state, "POST", "/analyze", json!({ "image_id": id })).await;
    assert_eq!(status, StatusCode::OK, "{gate}");
    assert_ne!(gate["verdict"], "reject", "{gate}");

    let (status, body) = call(
        &state,
        "POST",
        "/restore",
        json!({ "image_id": id, "reason": "用户说人脸糊，想修复" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["applied"], true, "{body}");
    assert_eq!(body["rolled_back"], false, "{body}");
    assert_eq!(body["identity"]["aligned"], true, "{body}");
    assert_eq!(body["identity"]["pass"], true, "{body}");
    assert!(
        body["identity"]["cosine"].as_f64().unwrap() >= 0.72,
        "{body}"
    );
    let roi = body["qc"]["checks"]
        .as_array()
        .expect("应有 qc checks")
        .iter()
        .find(|c| c["name"] == "roi_outside_identical")
        .expect("应有 roi 检查");
    assert_eq!(roi["status"], "pass", "{roi}");
    assert_eq!(roi["value"], 0, "{roi}");

    let session = &body["session"];
    assert_eq!(session["pointer"], 1, "{session}");
    assert_eq!(session["artifacts"].as_array().unwrap().len(), 1, "{session}");
    assert_eq!(session["quota"]["restores_used"], 1, "{session}");
    assert_eq!(session["quota"]["changes_used"], 1, "{session}");
    assert!(
        session["current"].as_str().unwrap().contains("01_restore"),
        "{session}"
    );

    // GPEN 用完即释放，不常驻。
    let (_, pool) = call(&state, "GET", "/pool", json!({})).await;
    assert!(
        !pool["hot"].as_array().unwrap().iter().any(|m| m == "gpen"),
        "{pool}"
    );

    // 1 次/会话：第二次直接 429。
    let (status, body) = call(
        &state,
        "POST",
        "/restore",
        json!({ "image_id": session["image_id"], "reason": "再来一次" }),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
    assert_eq!(body["error"]["code"], "quota_exceeded", "{body}");

    shutdown_all(&state).await;
}

#[tokio::test]
async fn restore_rolls_back_when_identity_fails() {
    if !has_gpen() {
        eprintln!("跳过：找不到 models/gpen/pytorch_model.pt（271MB，不入库）");
        return;
    }
    // 把阈值抬到 0.99：同图预检（~1.0）能过，GPEN 产物（实测 0.9494）过不了。
    // 这条路径不靠造假，走的是真实的"复检不过 → 丢暂存、指针不动"。
    let Some((_dir, state)) =
        setup_with(None, vec![("WHITEN_IDENTITY_THRESHOLD", "0.99")]).await
    else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;
    call(&state, "POST", "/analyze", json!({ "image_id": id })).await;

    let (status, body) = call(
        &state,
        "POST",
        "/restore",
        json!({ "image_id": id, "reason": "故意触发身份回退" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["applied"], false, "{body}");
    assert_eq!(body["rolled_back"], true, "{body}");
    assert_eq!(body["restore"]["rolled_back_reason"], "identity", "{body}");
    assert_eq!(body["identity"]["pass"], false, "{body}");

    let session = &body["session"];
    assert_eq!(session["pointer"], 0, "回退后指针必须原地不动：{session}");
    assert_eq!(session["artifacts"].as_array().unwrap().len(), 0, "{session}");
    assert_eq!(session["quota"]["restores_used"], 1, "{session}");
    assert_eq!(session["quota"]["changes_used"], 1, "{session}");

    shutdown_all(&state).await;
}

#[tokio::test]
async fn preview_and_crop_are_check_only() {
    let Some((dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;
    call(&state, "POST", "/analyze", json!({ "image_id": id })).await;

    let (status, preview) = call(&state, "GET", &format!("/preview/{id}"), json!({})).await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    let path = preview["path"].as_str().expect("预览应有 path");
    assert!(Path::new(path).exists(), "预览文件必须落盘");
    assert_eq!(preview["width"], 512, "{preview}");

    let (status, crop) =
        call(&state, "GET", &format!("/crop/{id}?face=0&size=512"), json!({})).await;
    assert_eq!(status, StatusCode::OK, "{crop}");
    let path = crop["path"].as_str().expect("裁片应有 path");
    assert!(Path::new(path).exists(), "裁片文件必须落盘");
    assert_eq!(crop["width"].as_u64().unwrap().max(crop["height"].as_u64().unwrap()), 512);
    assert!(crop["scale"].as_f64().unwrap() > 0.0, "{crop}");

    // 越界的人脸序号是参数错误，不是 500。
    let (status, body) = call(&state, "GET", &format!("/crop/{id}?face=9"), json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    // 检查类不动变更配额。
    let (_, session) = call(&state, "GET", &format!("/session/{id}"), json!({})).await;
    assert_eq!(session["quota"]["changes_used"], 0, "{session}");
    assert_eq!(session["quota"]["checks_used"], 3, "{session}");
    assert_eq!(session["artifacts"].as_array().unwrap().len(), 0, "{session}");
    let _ = dir;
    shutdown_all(&state).await;
}

#[tokio::test]
async fn export_checks_identity_and_qc() {
    let Some((dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;
    call(&state, "POST", "/analyze", json!({ "image_id": id })).await;
    let (status, _) = call(
        &state,
        "POST",
        "/op",
        json!({ "image_id": id, "op": "brighten", "strength": 0.15 }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, body) = call(&state, "POST", "/export", json!({ "image_id": id })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["pointer"], 1, "{body}");
    assert_eq!(body["identity"]["pass"], true, "{body}");
    let path = body["path"].as_str().unwrap();
    assert!(Path::new(path).exists(), "导出文件必须存在：{path}");
    assert!(
        Path::new(path).starts_with(dir.path().join("renders")),
        "必须落在 renders/ 里：{path}"
    );

    // QC fail：smile + strength=1.0 的美白会 fail，但不带 force 不许导出。
    let smile = new_session(&state, "smile.png").await;
    call(&state, "POST", "/analyze", json!({ "image_id": smile })).await;
    let (status, whiten) = call(
        &state,
        "POST",
        "/whiten",
        json!({ "image_id": smile, "strength": 1.0 }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{whiten}");
    assert_eq!(whiten["result"]["qc"]["pass"], false, "{whiten}");

    let (status, body) = call(&state, "POST", "/export", json!({ "image_id": smile })).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["code"], "qc_failed", "{body}");

    let (status, body) = call(
        &state,
        "POST",
        "/export",
        json!({ "image_id": smile, "force": true }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["forced"], true, "{body}");
    assert_eq!(body["qc"]["pass"], false, "{body}");
    shutdown_all(&state).await;
}

#[tokio::test]
async fn undo_walks_back_and_still_exports() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;
    call(&state, "POST", "/analyze", json!({ "image_id": id, "force": true })).await;
    call(
        &state,
        "POST",
        "/op",
        json!({ "image_id": id, "op": "brighten", "strength": 0.15 }),
    )
    .await;
    call(
        &state,
        "POST",
        "/op",
        json!({ "image_id": id, "op": "contrast", "strength": 0.2 }),
    )
    .await;

    let (_, session) = call(&state, "GET", &format!("/session/{id}"), json!({})).await;
    assert_eq!(session["pointer"], 2, "{session}");

    let (status, body) = call(&state, "POST", &format!("/session/{id}/undo"), json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["pointer"], 1, "{body}");
    let brighten_id = body["artifacts"][0]["id"].as_str().unwrap().to_string();
    let (status, export) = call(&state, "POST", "/export", json!({ "image_id": id, "force": true })).await;
    assert_eq!(status, StatusCode::OK, "{export}");
    assert_eq!(export["pointer"], 1, "{export}");
    assert!(export["kind"].as_str().unwrap().contains("brighten"), "{export}");

    // 退回 A 之后另起一版 C：父版本必须是 A，不能再 undo 回被放弃的 B。
    let (status, session) = call(
        &state,
        "POST",
        "/op",
        json!({ "image_id": id, "op": "contrast", "strength": 0.2 }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{session}");
    let session = &session["session"];
    assert_eq!(session["pointer"], 3, "{session}");
    assert_eq!(session["undo_depth"], 2, "分支之后深度按父链算：{session}");
    assert_eq!(
        session["artifacts"][2]["parent_id"], brighten_id,
        "新产物的父版本必须是 A：{session}"
    );

    let (status, body) = call(&state, "POST", &format!("/session/{id}/undo"), json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["pointer"], 1, "undo 必须沿父链回到 A：{body}");
    assert!(
        body["undone_to"]
            .as_str()
            .unwrap()
            .ends_with("01_brighten.png"),
        "{body}"
    );

    let (status, body) = call(&state, "POST", &format!("/session/{id}/undo"), json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["pointer"], 0, "{body}");
    let (status, export) = call(&state, "POST", "/export", json!({ "image_id": id, "force": true })).await;
    assert_eq!(status, StatusCode::OK, "{export}");
    assert_eq!(export["pointer"], 0, "{export}");
    assert_eq!(export["kind"], "original", "{export}");

    // 已经在原图，再 undo 是 409 而不是 500。
    let (status, body) = call(&state, "POST", &format!("/session/{id}/undo"), json!({})).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    shutdown_all(&state).await;
}

#[tokio::test]
async fn metrics_reports_quality_with_or_without_musiq() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;

    let (status, body) = call(&state, "GET", &format!("/metrics/{id}"), json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let quality = &body["quality"];
    let source = quality["score_source"].as_str().expect("必须有来源");
    let score = quality["score"].as_f64().unwrap();
    assert!(score > 0.0 && score <= 100.0, "{quality}");
    match source {
        // 有权重：MUSIQ 分数，降级标志必须是 false
        "musiq" => {
            assert_eq!(quality["degraded"], false, "{quality}");
            assert!(quality["musiq"]["score"].is_number(), "{quality}");
        }
        // 没权重：手工分，必须写明原因
        "manual" => {
            assert_eq!(quality["degraded"], true, "{quality}");
            assert!(
                quality["degraded_reason"].as_str().unwrap_or("").contains("MUSIQ"),
                "{quality}"
            );
            assert!(quality["musiq"].is_null());
        }
        other => panic!("未知的 score_source：{other}"),
    }

    // 检查类端点只占检查额度，不动变更额度。
    let (_, session) = call(&state, "GET", &format!("/session/{id}"), json!({})).await;
    assert_eq!(session["quota"]["changes_used"], 0, "{session}");
    assert_eq!(session["quota"]["checks_used"], 1, "{session}");

    shutdown_all(&state).await;
}

#[tokio::test]
async fn health_reports_external_weight_state() {
    let Some((_dir, state)) = setup().await else {
        return;
    };
    let (status, body) = call(&state, "GET", "/health", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // 测试里的 AppState 不托管权重，不能被自动下载状态影响。
    assert_eq!(body["weights"]["managed"], false, "{body}");
    assert_eq!(body["weights"]["state"], "ready", "{body}");
    shutdown_all(&state).await;
}

#[tokio::test]
async fn restore_reports_weight_download_without_touching_quota() {
    use std::sync::{Arc, Mutex};
    use whiten_backend::weights::WeightsStatus;

    let Some((_dir, state)) = setup().await else {
        return;
    };
    let id = new_session(&state, "face_test.jpg").await;
    let (status, gate) = call(&state, "POST", "/analyze", json!({ "image_id": id })).await;
    assert_eq!(status, StatusCode::OK, "{gate}");
    // 模拟服务端启动后的状态：GPEN 还没下完。
    let state = state.attach_weights(Arc::new(Mutex::new(WeightsStatus {
        managed: true,
        auto: true,
        state: "downloading",
        missing: vec!["gpen"],
        detail: Some("  32.0MB / 271.0MB（11%）".into()),
        hint: None,
    })));

    let (status, body) = call(
        &state,
        "POST",
        "/restore",
        json!({ "image_id": id, "reason": "用户说脸糊" }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["code"], "model_unavailable", "{body}");
    assert!(
        body["error"]["message"].as_str().unwrap().contains("正在自动下载"),
        "{body}"
    );
    assert!(
        body["error"]["hint"].as_str().unwrap().contains("/health"),
        "{body}"
    );

    // 权重没就绪：不扣配额、不建产物。
    let (_, session) = call(&state, "GET", &format!("/session/{id}"), json!({})).await;
    assert_eq!(session["quota"]["restores_used"], 0, "{session}");
    assert_eq!(session["artifacts"].as_array().unwrap().len(), 0, "{session}");
    shutdown_all(&state).await;
}
