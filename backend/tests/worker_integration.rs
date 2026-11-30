//! worker 子进程的集成测试：真起一个 Python 进程，走完整 JSONL 协议。
//!
//! 没有 Python 或 worker 目录时自动跳过，不让没装环境的机器红一片。

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::json;
use whiten_backend::worker::{SpawnConfig, Worker, WorkerState, MAX_RESTARTS};

fn project_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("backend 应该在工作区下一级")
        .to_path_buf()
}

fn find_python() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("WHITEN_TEST_PYTHON") {
        let p = PathBuf::from(raw);
        if p.exists() {
            return Some(p);
        }
    }
    let venv = project_root().join(".venv").join("bin").join("python");
    if venv.exists() {
        return Some(venv);
    }
    for name in ["python3", "python"] {
        let ok = std::process::Command::new(name)
            .arg("--version")
            .output()
            .map(|out| out.status.success())
            .unwrap_or(false);
        if ok {
            return Some(PathBuf::from(name));
        }
    }
    None
}

fn spawn_config() -> Option<SpawnConfig> {
    let root = project_root();
    let worker_dir = root.join("worker");
    if !worker_dir.join("whiten_worker").join("__main__.py").is_file() {
        eprintln!("跳过：找不到 worker/whiten_worker/__main__.py");
        return None;
    }
    let Some(python) = find_python() else {
        eprintln!("跳过：找不到 Python 解释器");
        return None;
    };
    Some(SpawnConfig {
        python,
        root: root.clone(),
        worker_dir,
        models_dir: root.join("models"),
        device: "cpu".to_string(),
        // 测试默认不预热：不然每个用例都要等真模型加载，越往后越慢。
        extra_env: vec![("WHITEN_WARMUP".to_string(), "off".to_string())],
    })
}

#[tokio::test]
async fn starts_and_reports_pool() {
    let Some(cfg) = spawn_config() else { return };
    let worker = Worker::start(cfg).await.expect("worker 应能启动");

    let status = worker.status();
    assert_eq!(status.state, WorkerState::Ready);
    assert_eq!(status.device.as_deref(), Some("cpu"));

    let pool = worker
        .request("pool_status", json!({}))
        .await
        .expect("pool_status 应成功");
    assert_eq!(pool["budget_mb"], 4096);
    assert_eq!(pool["max_resident"], 6);
    assert!(pool["models"].as_array().unwrap().len() >= 10);
    // spawn_config 固定 WHITEN_WARMUP=off：必须真的一个都不预热（阶段 9 的回归点：
    // 空列表曾被当成 auto，白白加载 480MB）。
    assert!(
        status.warmup.is_empty(),
        "WHITEN_WARMUP=off 时不应预热：{:?}",
        status.warmup
    );
    // 预热数量由 WHITEN_WARMUP 决定；这里断言"池里的热模型 == init 报告的预热列表"
    let hot = pool["hot"].as_array().unwrap();
    assert_eq!(
        hot.len(),
        status.warmup.len(),
        "热模型与 init 预热列表不一致：hot={hot:?} warmup={:?}",
        status.warmup
    );

    worker.shutdown().await;
}

#[tokio::test]
async fn unknown_method_returns_error_not_panic() {
    let Some(cfg) = spawn_config() else { return };
    let worker = Worker::start(cfg).await.expect("worker 应能启动");

    let err = worker
        .request("nope_not_a_method", json!({}))
        .await
        .expect_err("未知方法必须报错");
    assert_eq!(err.code(), "unknown_method");

    let err = worker
        .request("whiten", json!({}))
        .await
        .expect_err("缺少 input/output 必须报错");
    assert_eq!(err.code(), "bad_request");

    let err = worker
        .request("restore", json!({}))
        .await
        .expect_err("缺少 input 必须报错");
    assert_eq!(err.code(), "bad_request");

    let err = worker
        .request("ground", json!({}))
        .await
        .expect_err("未实现方法必须报错");
    assert_eq!(err.code(), "not_implemented");

    assert_eq!(worker.status().state, WorkerState::Ready, "报错不能把 worker 带走");
    worker.shutdown().await;
}

#[tokio::test]
async fn dirty_stdout_is_survivable() {
    let Some(cfg) = spawn_config() else { return };
    let worker = Worker::start(cfg).await.expect("worker 应能启动");

    let result = worker
        .request("_selftest_dirty", json!({}))
        .await
        .expect("脏输出不应影响本次请求");
    assert_eq!(result["dirty"], true);

    // 脏行之后，协议仍然正常
    let pong = worker.request("ping", json!({})).await.expect("ping 应成功");
    assert_eq!(pong["pong"], true);
    assert_eq!(worker.status().state, WorkerState::Ready);

    worker.shutdown().await;
}

#[tokio::test]
async fn timeout_returns_worker_timeout() {
    let Some(cfg) = spawn_config() else { return };
    let worker = Worker::start(cfg).await.expect("worker 应能启动");

    let err = worker
        .request_with_timeout(
            "_selftest_sleep",
            json!({ "ms": 800 }),
            Duration::from_millis(120),
        )
        .await
        .expect_err("应当超时");
    assert_eq!(err.code(), "worker_timeout");

    // 超时后旧任务必须被真的停掉：worker 被杀并重启，等它回来。
    let mut ready = false;
    for _ in 0..60 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if worker.request("ping", json!({})).await.is_ok() {
            ready = true;
            break;
        }
    }
    assert!(ready, "超时杀进程后 worker 应在 6 秒内重启");
    assert_eq!(worker.status().state, WorkerState::Ready);
    assert_eq!(
        worker.status().restarts, 0,
        "超时主动重启不该消耗崩溃重启预算"
    );
    let pong = worker.request("ping", json!({})).await.expect("ping 应成功");
    assert_eq!(pong["pong"], true);

    worker.shutdown().await;
}

#[tokio::test]
async fn crash_is_restarted_and_pending_fail_closed() {
    let Some(cfg) = spawn_config() else { return };
    let worker = Worker::start(cfg).await.expect("worker 应能启动");

    let err = worker
        .request("_selftest_crash", json!({}))
        .await
        .expect_err("崩溃时挂起请求必须失败返回");
    assert!(
        matches!(err.code(), "worker_closed" | "worker_timeout"),
        "实际错误码：{}",
        err.code()
    );

    // 等重启 + init 回来
    let mut ready = false;
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if worker.request("ping", json!({})).await.is_ok() {
            ready = true;
            break;
        }
    }
    assert!(ready, "worker 应在 4 秒内重启完成");

    let status = worker.status();
    assert!(status.restarts >= 1, "重启计数应被记录");
    assert!(
        status.restarts <= MAX_RESTARTS,
        "重启计数不应超过上限：{}",
        status.restarts
    );

    worker.shutdown().await;
}

#[tokio::test]
async fn shutdown_then_request_fails_closed() {
    let Some(cfg) = spawn_config() else { return };
    let worker = Worker::start(cfg).await.expect("worker 应能启动");
    worker.shutdown().await;

    // 给读线程一点时间收尾
    tokio::time::sleep(Duration::from_millis(200)).await;
    let err = worker
        .request("ping", json!({}))
        .await
        .expect_err("关闭后请求必须失败");
    assert!(
        matches!(
            err.code(),
            "worker_closed" | "worker_timeout" | "worker_spawn_failed"
        ),
        "实际错误码：{}",
        err.code()
    );
}

/// 写一张极小的 PPM（cv2 能解码），避免测试依赖仓库里的样例图。
fn write_ppm(path: &std::path::Path, width: u32, height: u32) {
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for y in 0..height {
        for x in 0..width {
            // 带一点条纹纹理，避免全平导致高频指标为 0
            let v = ((x * 7 + y * 3) % 200) as u8;
            bytes.extend_from_slice(&[120u8.saturating_add(v / 4), 160, 200]);
        }
    }
    std::fs::write(path, bytes).unwrap();
}

#[tokio::test]
async fn qc_runs_without_any_model() {
    let Some(cfg) = spawn_config() else { return };
    let worker = Worker::start(cfg).await.expect("worker 应能启动");

    let dir = tempfile::tempdir().unwrap();
    let img = dir.path().join("a.ppm");
    write_ppm(&img, 128, 96);

    let result = worker
        .request("qc", json!({ "input": img.display().to_string() }))
        .await
        .expect("qc 不应依赖模型");

    assert_eq!(result["pass"], true);
    assert_eq!(result["width"], 128);
    assert_eq!(result["height"], 96);
    let names: Vec<&str> = result["checks"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["name"].as_str())
        .collect();
    assert!(names.contains(&"clipping"));
    assert!(!names.contains(&"seam"), "没有 tile 网格时不该查接缝");

    let with_bounds = worker
        .request(
            "qc",
            json!({
                "input": img.display().to_string(),
                "boundaries": { "xs": [64], "ys": [64] },
            }),
        )
        .await
        .expect("qc 应成功");
    let names: Vec<&str> = with_bounds["checks"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["name"].as_str())
        .collect();
    assert!(names.contains(&"seam"), "给了网格就该查接缝：{names:?}");

    // 带参照图时应当出现 ROI 一致性检查，且改一个像素就要被抓到
    let changed = dir.path().join("b.ppm");
    let mut raw = std::fs::read(&img).unwrap();
    let header_len = raw
        .iter()
        .enumerate()
        .filter(|(_, b)| **b == b'\n')
        .nth(2)
        .map(|(i, _)| i + 1)
        .unwrap();
    raw[header_len + 5] ^= 0x1f;
    std::fs::write(&changed, raw).unwrap();

    let result = worker
        .request(
            "qc",
            json!({
                "input": changed.display().to_string(),
                "ref": img.display().to_string(),
            }),
        )
        .await
        .expect("qc 带参照图应成功");
    let roi = result["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "roi_outside_identical")
        .expect("应当有 roi 一致性检查");
    assert_eq!(roi["status"], "fail");
    assert!(roi["value"].as_i64().unwrap() >= 1);

    worker.shutdown().await;
}

/// 美白 + 局部算子端到端：不依赖 torch，只用人脸检测 YuNet。
#[tokio::test]
async fn whiten_and_ops_end_to_end() {
    let Some(cfg) = spawn_config() else { return };
    let sample = project_root().join("samples").join("face_test.jpg");
    if !sample.exists() {
        eprintln!("跳过：找不到 samples/face_test.jpg");
        return;
    }
    let worker = Worker::start(cfg).await.expect("worker 应能启动");
    let dir = tempfile::tempdir().unwrap();

    let out = dir.path().join("whiten.png");
    let mask = dir.path().join("skin.png");
    let result = worker
        .request(
            "whiten",
            json!({
                "input": sample.display().to_string(),
                "output": out.display().to_string(),
                "strength": 0.35,
                "region": "skin",
                "mask": mask.display().to_string(),
            }),
        )
        .await
        .expect("美白应成功");
    assert!(out.exists(), "产物必须落盘");
    assert!(mask.exists(), "区域掩膜必须落盘");
    assert_eq!(result["width"], 512);
    assert_eq!(result["light"]["cast"], "neutral");
    assert!(result["changed_px"].as_i64().unwrap() > 0);
    assert!(!result["faces"].as_array().unwrap().is_empty());

    // QC 用真实产物 + 真实掩膜：掩膜外一个像素都不能变。
    let qc = worker
        .request(
            "qc",
            json!({
                "input": out.display().to_string(),
                "ref": sample.display().to_string(),
                "mask": mask.display().to_string(),
                "faces": result["faces"],
            }),
        )
        .await
        .expect("qc 应成功");
    let roi = qc["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "roi_outside_identical")
        .expect("应有掩膜外一致性检查");
    assert_eq!(roi["status"], "pass", "{roi}");
    assert_eq!(roi["value"], 0);

    // strength=0 必须逐像素一致。
    let zero = dir.path().join("zero.png");
    let z = worker
        .request(
            "op",
            json!({
                "op": "brighten",
                "input": sample.display().to_string(),
                "output": zero.display().to_string(),
                "strength": 0.0,
                "region": "all",
            }),
        )
        .await
        .expect("op 应成功");
    assert_eq!(z["changed_px"], 0);
    assert!(zero.exists());

    // 影调算子真实生效。
    let bright = dir.path().join("bright.png");
    let b = worker
        .request(
            "op",
            json!({
                "op": "brighten",
                "input": sample.display().to_string(),
                "output": bright.display().to_string(),
                "strength": 0.5,
                "region": "all",
            }),
        )
        .await
        .expect("brighten 应成功");
    assert!(b["changed_px"].as_i64().unwrap() > 0);

    // 阶段 7 已上线：闭嘴样例必须明确报 no_teeth，而不是乱涂。
    let err = worker
        .request(
            "op",
            json!({
                "op": "teeth_whiten",
                "input": sample.display().to_string(),
                "output": bright.display().to_string(),
                "strength": 0.5,
            }),
        )
        .await
        .expect_err("闭嘴样例应报 no_teeth");
    assert_eq!(err.code(), "no_teeth");

    // 仍未实现的算子继续明确报 not_implemented。
    let err = worker
        .request(
            "op",
            json!({
                "op": "blemish_remove",
                "input": sample.display().to_string(),
                "output": bright.display().to_string(),
                "strength": 0.5,
            }),
        )
        .await
        .expect_err("未实现的算子必须报错");
    assert_eq!(err.code(), "not_implemented");

    worker.shutdown().await;
}

/// 阶段 7：牙齿美白、眼白亮眼、FaceMesh 关键点端到端。
#[tokio::test]
async fn teeth_and_eyes_end_to_end() {
    let Some(cfg) = spawn_config() else { return };
    let smile = project_root().join("samples").join("smile_cc0.jpg");
    let face = project_root().join("samples").join("face_test.jpg");
    if !smile.exists() || !face.exists() {
        eprintln!("跳过：缺少 smile_cc0.jpg / face_test.jpg");
        return;
    }
    let worker = Worker::start(cfg).await.expect("worker 应能启动");
    let dir = tempfile::tempdir().unwrap();

    // 牙齿：张嘴样例必须真的改到牙齿，并且掩膜外 0 改动。
    let teeth_out = dir.path().join("teeth.png");
    let teeth_mask = dir.path().join("teeth_mask.png");
    let result = worker
        .request(
            "op",
            json!({
                "op": "teeth_whiten",
                "input": smile.display().to_string(),
                "output": teeth_out.display().to_string(),
                "strength": 0.7,
                "region": "teeth",
                "mask": teeth_mask.display().to_string(),
            }),
        )
        .await
        .expect("牙齿美白应成功");
    assert!(teeth_out.exists() && teeth_mask.exists());
    assert!(result["changed_px"].as_i64().unwrap() > 0);
    assert!(result["mask_coverage"].as_f64().unwrap() > 0.0);
    assert!(!result["faces"].as_array().unwrap().is_empty());

    let qc = worker
        .request(
            "qc",
            json!({
                "input": teeth_out.display().to_string(),
                "ref": smile.display().to_string(),
                "mask": teeth_mask.display().to_string(),
                "faces": result["faces"],
            }),
        )
        .await
        .expect("qc 应成功");
    let roi = qc["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "roi_outside_identical")
        .expect("应有掩膜外一致性检查");
    assert_eq!(roi["value"], 0, "{roi}");

    // 眼白：只提亮，不换区域。
    let eye_out = dir.path().join("eye.png");
    let eye = worker
        .request(
            "op",
            json!({
                "op": "eye_brighten",
                "input": face.display().to_string(),
                "output": eye_out.display().to_string(),
                "strength": 0.8,
                "region": "eye_white",
            }),
        )
        .await
        .expect("眼白提亮应成功");
    assert!(eye["changed_px"].as_i64().unwrap() > 0);

    // 区域不能换：换成 all 必须拒绝，避免把整张图当眼白。
    let err = worker
        .request(
            "op",
            json!({
                "op": "eye_brighten",
                "input": face.display().to_string(),
                "output": eye_out.display().to_string(),
                "strength": 0.5,
                "region": "all",
            }),
        )
        .await
        .expect_err("错误区域必须报错");
    assert_eq!(err.code(), "bad_request");

    // FaceMesh 方法：478 点 + 姿态。
    let lm = worker
        .request("landmarks", json!({ "input": face.display().to_string() }))
        .await
        .expect("landmarks 应成功");
    assert_eq!(lm["count"], 1);
    assert_eq!(lm["faces"][0]["points"].as_array().unwrap().len(), 478);
    assert!(lm["faces"][0]["pose"]["eye_open"].as_f64().unwrap() > 0.0);

    worker.shutdown().await;
}

/// 真跑一次 4x 超分（需要 torch + 已下载权重，CPU 上要几十秒到几分钟）。
/// 默认不跑：`cargo test --test worker_integration -- --ignored`
#[tokio::test]
#[ignore = "需要 torch 与 Swin2SR 权重，CPU 上较慢"]
async fn upscale_end_to_end() {
    let Some(cfg) = spawn_config() else { return };
    let worker = Worker::start(cfg).await.expect("worker 应能启动");

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("in.ppm");
    let dst = dir.path().join("out.png");
    write_ppm(&src, 128, 128);

    let result = worker
        .request(
            "upscale",
            json!({
                "input": src.display().to_string(),
                "output": dst.display().to_string(),
                "target_long_side": 512,
                "tile": 256,
                "overlap": 32,
            }),
        )
        .await
        .expect("超分应成功");

    assert_eq!(result["width"], 512);
    assert_eq!(result["height"], 512);
    assert!(dst.exists(), "输出文件应当落盘");

    // 接缝检查必须过：带上 worker 回报的 tile 网格（没有网格就不查接缝）
    let qc = worker
        .request(
            "qc",
            json!({
                "input": dst.display().to_string(),
                "ref": src.display().to_string(),
                "boundaries": { "xs": [128, 256, 384], "ys": [128, 256, 384] },
            }),
        )
        .await
        .expect("qc 应成功");
    let seam = qc["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "seam")
        .expect("应当有 seam 检查");
    assert_ne!(seam["status"], "fail", "接缝检查不应失败：{seam:?}");

    worker.shutdown().await;
}
