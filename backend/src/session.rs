//! 会话与产物注册表。
//!
//! 一个会话 = 一张图从载入到导出的全部状态。产物编号由 Rust 分配，Python 只按
//! 给定路径写文件；指针与 undo 栈也在这里，Python 侧不保留任何状态。

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use chrono::{DateTime, Utc};
use serde::Serialize;
use serde_json::json;
use uuid::Uuid;

use crate::config::Config;
use crate::error::{AppError, AppResult};
use crate::guard::{Op, Quota, Region};

/// 人脸门禁结论。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GateVerdict {
    Pass,
    Warn,
    Reject,
}

#[derive(Debug, Clone, Serialize)]
pub struct GateReport {
    pub verdict: GateVerdict,
    pub warnings: Vec<String>,
}

impl GateReport {
    pub fn passed(&self) -> bool {
        self.verdict != GateVerdict::Reject
    }

    /// 没有跑过 gate 时按"不阻断"处理，但会带一条提示，避免静默通过。
    pub fn absent_note() -> Self {
        Self {
            verdict: GateVerdict::Warn,
            warnings: vec!["尚未执行人脸门禁（analyze 未接入）".into()],
        }
    }
}

/// 一个产物文件。
#[derive(Debug, Clone)]
pub struct Artifact {
    pub seq: u32,
    pub kind: String,
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub created_at: DateTime<Utc>,
    pub reason: Option<String>,
    pub qc: Option<serde_json::Value>,
    /// 超分产物的 tile 网格，QC 的接缝检查要用它。
    pub boundaries: Option<serde_json::Value>,
    /// 这一步的区域掩膜。QC 的 `roi_outside_identical` 要靠它区分"该变的"。
    pub mask: Option<PathBuf>,
}

impl Artifact {
    fn to_json(&self) -> serde_json::Value {
        json!({
            "seq": self.seq,
            "kind": self.kind,
            "path": self.path.display().to_string(),
            "width": self.width,
            "height": self.height,
            "created_at": self.created_at.to_rfc3339(),
            "reason": self.reason,
            "qc": self.qc,
            "boundaries": self.boundaries,
            "mask": self.mask.as_ref().map(|p| p.display().to_string()),
        })
    }
}

#[derive(Debug)]
pub struct Session {
    pub id: Uuid,
    pub dir: PathBuf,
    pub original: PathBuf,
    pub width: u32,
    pub height: u32,
    pub faces: usize,
    /// 最近一次检测到的人脸（bbox + landmarks）。QC 的假面检查要用它。
    pub faces_data: Option<serde_json::Value>,
    pub gate: Option<GateReport>,
    pub artifacts: Vec<Artifact>,
    /// 0 = 原图；n = `artifacts[n-1]`。
    pub pointer: usize,
    /// 正在生成、还没提交的产物。
    ///
    /// 推理期间它不在 `artifacts` 里、指针也不动——所以这期间 `current_path()`
    /// 仍然指向上一次成功的图，QC / 读取看到的都是完整状态。生成并验证成功后由
    /// `commit_artifact` 一次性提交。
    pub staging: Option<Artifact>,
    pub quota: Quota,
    pub created_at: DateTime<Utc>,
    /// 原图（还没有产物）时的 QC 结果。
    pub last_qc: Option<serde_json::Value>,
    /// 会话级操作锁：同一个会话的变更类请求必须串行。
    ///
    /// 超分要跑几分钟，这期间如果第二个请求进来，它会看到前一个"已登记但还没写完"
    /// 的产物（尺寸 0×0、文件不存在），接着拿它当输入——错误很难复现也很难查。
    pub op_lock: Arc<tokio::sync::Mutex<()>>,
}

impl Session {
    pub fn create(config: &Config, input: &Path, width: u32, height: u32) -> AppResult<Self> {
        let id = Uuid::new_v4();
        let dir = config.sessions_dir.join(id.to_string());
        fs::create_dir_all(dir.join("artifacts"))?;
        fs::create_dir_all(dir.join("masks"))?;
        fs::create_dir_all(dir.join("crops"))?;
        let original = dir.join("original.png");
        fs::copy(input, &original)?;
        Ok(Self {
            id,
            dir,
            original,
            width,
            height,
            faces: 0,
            faces_data: None,
            gate: None,
            artifacts: Vec::new(),
            pointer: 0,
            staging: None,
            quota: Quota::new(),
            created_at: Utc::now(),
            last_qc: None,
            op_lock: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    pub fn artifact_dir(&self) -> PathBuf {
        self.dir.join("artifacts")
    }

    pub fn masks_dir(&self) -> PathBuf {
        self.dir.join("masks")
    }

    pub fn crops_dir(&self) -> PathBuf {
        self.dir.join("crops")
    }

    /// 当前指针指向的文件。
    /// 拿会话操作锁（跨 await 安全，不要和 std Mutex 混用）。
    pub fn op_lock(&self) -> Arc<tokio::sync::Mutex<()>> {
        self.op_lock.clone()
    }

    pub fn current_path(&self) -> PathBuf {
        if self.pointer == 0 {
            self.original.clone()
        } else {
            self.artifacts[self.pointer - 1].path.clone()
        }
    }

    /// 当前产物的尺寸（还在原图时就是原图尺寸）。
    pub fn current_dims(&self) -> (u32, u32) {
        match self.current_artifact() {
            Some(artifact) => (artifact.width, artifact.height),
            None => (self.width, self.height),
        }
    }

    /// 参照图（上一版产物或原图）的尺寸。
    pub fn reference_dims(&self) -> (u32, u32) {
        if self.pointer > 1 {
            let prev = &self.artifacts[self.pointer - 2];
            (prev.width, prev.height)
        } else {
            (self.width, self.height)
        }
    }

    /// 参照图能不能拿来逐像素比较。
    ///
    /// 超分产物尺寸变了，拿它和 512 的原图比尺寸/逐像素没有意义——那会让 QC
    /// 报 `size_match fail`，agent 以为超分失败了。
    pub fn reference_is_comparable(&self) -> bool {
        self.current_dims() == self.reference_dims()
    }

    pub fn current_artifact(&self) -> Option<&Artifact> {
        if self.pointer == 0 {
            None
        } else {
            self.artifacts.get(self.pointer - 1)
        }
    }

    /// 开始一个产物，登记为 **暂存**（staging），不动指针、不进 `artifacts`。
    ///
    /// 文件由 worker 按返回的路径写入。这期间 `current_path()` 仍指向上一次成功的
    /// 图，所以并发的 `/qc`、`GET /session` 不会读到半成品。生成并校验通过后，
    /// 调用方必须 `commit_artifact()` 才真正生效；失败或断连走 `discard_staging()`。
    pub fn begin_artifact(
        &mut self,
        kind: &str,
        width: u32,
        height: u32,
        reason: Option<String>,
    ) -> AppResult<Artifact> {
        if self.staging.is_some() {
            return Err(AppError::conflict(
                "已有正在生成的产物，同一会话的变更必须串行",
            ));
        }
        let seq = self.artifacts.len() as u32 + 1;
        let name = format!("{seq:02}_{kind}.png");
        let path = self.artifact_dir().join(name);
        // 上次崩溃/断连可能留下同名半成品：先清掉，别让它冒充已完成产物。
        if path.exists() {
            let _ = fs::remove_file(&path);
        }
        let artifact = Artifact {
            seq,
            kind: kind.to_string(),
            path,
            width,
            height,
            created_at: Utc::now(),
            reason,
            qc: None,
            boundaries: None,
            mask: None,
        };
        self.staging = Some(artifact.clone());
        Ok(artifact)
    }

    /// 正在生成的产物（没有就是 None）。QC 结论、掩膜都先挂到它身上。
    pub fn staging_artifact(&self) -> Option<&Artifact> {
        self.staging.as_ref()
    }

    /// 回填暂存产物的真实尺寸（worker 跑完才知道）。
    pub fn finish_artifact(&mut self, width: u32, height: u32) {
        if let Some(artifact) = self.staging.as_mut() {
            artifact.width = width;
            artifact.height = height;
        }
    }

    /// 提交暂存产物：追加进 `artifacts` 并移动指针。
    /// **只有生成与校验都通过后才该调用**。
    pub fn commit_artifact(&mut self) -> Option<Artifact> {
        let artifact = self.staging.take()?;
        self.artifacts.push(artifact.clone());
        self.pointer = self.artifacts.len();
        Some(artifact)
    }

    /// 放弃暂存产物：删掉它的文件和掩膜，指针原地不动。
    pub fn discard_staging(&mut self) -> Option<PathBuf> {
        let artifact = self.staging.take()?;
        let _ = fs::remove_file(&artifact.path);
        if let Some(mask) = artifact.mask.as_ref() {
            let _ = fs::remove_file(mask);
        }
        // mask 文件名带产物序号，worker 也可能写完 mask 却没写产物。
        let mask = self
            .masks_dir()
            .join(format!("{:02}_{}.png", artifact.seq, artifact.kind));
        let _ = fs::remove_file(mask);
        Some(artifact.path)
    }

    /// "这一步"的挂载目标：优先暂存产物，其次当前已完成产物。
    fn target_mut(&mut self) -> Option<&mut Artifact> {
        let pointer = self.pointer;
        match self.staging.as_mut() {
            Some(artifact) => Some(artifact),
            None if pointer > 0 => self.artifacts.get_mut(pointer - 1),
            None => None,
        }
    }

    /// 记录这一步产物的 tile 网格（超分专用）。
    pub fn set_boundaries(&mut self, boundaries: serde_json::Value) {
        if let Some(artifact) = self.target_mut() {
            artifact.boundaries = Some(boundaries);
        }
    }

    /// 当前产物记录的 tile 网格。
    pub fn current_boundaries(&self) -> Option<serde_json::Value> {
        self.current_artifact().and_then(|a| a.boundaries.clone())
    }

    /// 给这一步产物挂上区域掩膜（暂存期挂暂存产物）。
    pub fn set_mask(&mut self, path: PathBuf) {
        if let Some(artifact) = self.target_mut() {
            artifact.mask = Some(path);
        }
    }

    /// 当前产物可用的掩膜；文件不在（例如 undo 清空了 masks）就返回 None。
    pub fn current_mask(&self) -> Option<PathBuf> {
        self.current_artifact()
            .and_then(|a| a.mask.clone())
            .filter(|p| p.exists())
    }

    /// 把一次 QC 结果挂到这一步的产物上：暂存期挂暂存产物，
    /// 否则挂当前产物；还没有产物（还在原图）时挂到会话级。
    pub fn attach_qc(&mut self, qc: serde_json::Value) {
        if self.staging.is_none() && self.pointer == 0 {
            self.last_qc = Some(qc);
            return;
        }
        if let Some(artifact) = self.target_mut() {
            artifact.qc = Some(qc);
        }
    }

    /// 回退一步。只动指针，不删产物。
    ///
    /// mask 是"这一步"的派生物，文件名带产物序号（`03_whiten.png`）。回退时只删
    /// 序号大于新指针的 mask，保留目标产物自己的那一张——否则回退后再跑 QC 会拿
    /// 不到 mask，把整张图都当成 ROI，报出几十万像素"越界"。
    pub fn undo(&mut self) -> AppResult<PathBuf> {
        if self.pointer == 0 {
            return Err(AppError::conflict("已经在初始版本，没有可回退的产物"));
        }
        self.pointer -= 1;
        let keep = self.pointer as u32;
        if let Ok(entries) = fs::read_dir(self.masks_dir()) {
            for entry in entries.flatten() {
                let path = entry.path();
                let seq = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .and_then(|name| name.split('_').next())
                    .and_then(|head| head.parse::<u32>().ok());
                match seq {
                    Some(seq) if seq <= keep => {}
                    // 解析不出序号的（旧格式 skin.png）无法确认归属，一并清掉。
                    _ => {
                        let _ = fs::remove_file(&path);
                    }
                }
            }
        }
        for artifact in self.artifacts.iter_mut() {
            if artifact.seq > keep {
                artifact.mask = None;
            }
        }
        Ok(self.current_path())
    }

    /// 几何算子会改画布：清空 masks、裁片与全部产物，回到原图。
    /// 调用方应随后立刻 `begin_artifact` 写入几何变换结果。
    pub fn reset_geometry(&mut self) -> AppResult<()> {
        clear_dir(&self.masks_dir())?;
        clear_dir(&self.crops_dir())?;
        clear_dir(&self.artifact_dir())?;
        self.artifacts.clear();
        self.pointer = 0;
        self.staging = None;
        Ok(())
    }

    /// 会话当前的默认门禁结论。
    pub fn gate_view(&self) -> GateReport {
        self.gate.clone().unwrap_or_else(GateReport::absent_note)
    }

    /// `op` 是否被门禁挡住。
    ///
    /// 只有依赖人脸的区域才吃 gate：一张脸被门禁拒绝时，磨皮/美白没有意义；
    /// 但 `region=all` 的整体调色和脸没关系，不该被一起挡住。
    pub fn ensure_op_allowed(&self, op: Op, region: Region) -> AppResult<()> {
        if op.requires_face() && self.faces == 0 {
            return Err(AppError::GateRejected {
                message: format!(
                    "算子 {} 需要人脸部件的 mask，当前会话未检测到人脸",
                    op.as_str()
                ),
                hint: Some("换一张包含正脸的照片，或先用需要人脸的算子之外的算子".into()),
            });
        }
        if matches!(region, Region::Face) && self.faces == 0 {
            return Err(AppError::GateRejected {
                message: "region=face 需要先检测到人脸".into(),
                hint: Some("先调用 /analyze，或改用 region=all / box:x,y,w,h".into()),
            });
        }
        if region.needs_face() {
            let gate = self.gate_view();
            if gate.verdict == GateVerdict::Reject {
                return Err(AppError::GateRejected {
                    message: "人脸门禁未通过，拒绝执行面部区域变更".into(),
                    hint: Some(gate.warnings.join("；")),
                });
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> serde_json::Value {
        json!({
            "image_id": self.id.to_string(),
            "original": self.original.display().to_string(),
            "width": self.width,
            "height": self.height,
            "faces": self.faces,
            "gate": self.gate,
            "pointer": self.pointer,
            "current": self.current_path().display().to_string(),
            // 推理中的产物：客户端据此区分"正在生成"和"已完成"，
            // `current` 始终是上一次成功的图。
            "staging": self.staging.as_ref().map(Artifact::to_json),
            "artifacts": self.artifacts.iter().map(Artifact::to_json).collect::<Vec<_>>(),
            "undo_depth": self.pointer,
            "last_qc": self.last_qc,
            "quota": self.quota.snapshot(),
            "created_at": self.created_at.to_rfc3339(),
        })
    }

    /// 原子写 `meta.json`：先写 `.tmp` 再 rename，断电不会留下半个文件。
    pub fn save_meta(&self) -> AppResult<()> {
        let meta = self.to_json();
        let bytes = serde_json::to_vec_pretty(&meta)?;
        let tmp = self.dir.join("meta.json.tmp");
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, self.dir.join("meta.json"))?;
        Ok(())
    }
}

fn clear_dir(dir: &Path) -> AppResult<()> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            fs::remove_dir_all(path)?;
        } else {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

/// 产物占位守卫。
///
/// 超分/磨皮会先登记产物再去等 worker（CPU 上要几分钟）。期间如果客户端断开，
/// axum 会直接 drop 掉 handler future，错误分支根本不会执行——产物就留成
/// "指针指向一个不存在的文件"的坏状态。这个守卫在 Drop 里撤掉未提交的产物。
pub struct PendingArtifact {
    session: Arc<Mutex<Session>>,
    committed: bool,
}

impl PendingArtifact {
    pub fn new(session: Arc<Mutex<Session>>) -> Self {
        Self {
            session,
            committed: false,
        }
    }

    /// 成功落盘后调用；不调用就会在 drop 时回滚。
    pub fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for PendingArtifact {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if let Ok(mut guard) = self.session.lock() {
            if guard.discard_staging().is_some() {
                let _ = guard.save_meta();
                tracing::warn!("产物未提交（请求被取消），已撤回暂存产物，指针未动");
            }
        }
    }
}

/// 会话表。锁粒度是"单个会话一把 Mutex"，会话之间互不阻塞。
#[derive(Default)]
pub struct SessionStore {
    inner: RwLock<HashMap<Uuid, Arc<Mutex<Session>>>>,
}

impl SessionStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&self, session: Session) -> Arc<Mutex<Session>> {
        let id = session.id;
        let shared = Arc::new(Mutex::new(session));
        self.inner
            .write()
            .expect("session store poisoned")
            .insert(id, shared.clone());
        shared
    }

    pub fn get(&self, id: &str) -> AppResult<Arc<Mutex<Session>>> {
        let uuid = Uuid::parse_str(id.trim())
            .map_err(|_| AppError::not_found(format!("会话 id 不合法：{id}")))?;
        self.inner
            .read()
            .expect("session store poisoned")
            .get(&uuid)
            .cloned()
            .ok_or_else(|| AppError::not_found(format!("会话不存在：{id}")))
    }

    pub fn len(&self) -> usize {
        self.inner.read().expect("session store poisoned").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// 只读文件头拿宽高，不把整张图读进内存。
pub fn probe_dimensions(path: &Path) -> AppResult<(u32, u32)> {
    let mut file = fs::File::open(path)?;
    let mut buf = vec![0u8; 64 * 1024];
    let n = file.read(&mut buf)?;
    buf.truncate(n);

    if buf.len() >= 24 && buf.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        let w = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let h = u32::from_be_bytes([buf[20], buf[21], buf[22], buf[23]]);
        if w > 0 && h > 0 {
            return Ok((w, h));
        }
    }

    if buf.starts_with(&[0xFF, 0xD8]) {
        if let Some(dims) = probe_jpeg(&buf) {
            return Ok(dims);
        }
    }

    Err(AppError::bad_request_hint(
        "无法识别图片格式（只支持 PNG / JPEG）".to_string(),
        "先转成 PNG 或 JPG 再导入；HEIC / WebP 暂不支持",
    ))
}

fn probe_jpeg(buf: &[u8]) -> Option<(u32, u32)> {
    let mut i = 2usize;
    while i + 4 <= buf.len() {
        if buf[i] != 0xFF {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < buf.len() && buf[j] == 0xFF {
            j += 1;
        }
        if j >= buf.len() {
            return None;
        }
        let marker = buf[j];
        // 无长度的标记
        if matches!(marker, 0xD8 | 0x01) || (0xD0..=0xD7).contains(&marker) {
            i = j + 1;
            continue;
        }
        // 到了压缩数据就没必要再找了
        if marker == 0xDA {
            return None;
        }
        let seg = j + 1;
        if seg + 2 > buf.len() {
            return None;
        }
        let len = u16::from_be_bytes([buf[seg], buf[seg + 1]]) as usize;
        if len < 2 {
            return None;
        }
        let is_sof = (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC);
        if is_sof {
            if seg + 7 > buf.len() {
                return None;
            }
            let h = u16::from_be_bytes([buf[seg + 3], buf[seg + 4]]) as u32;
            let w = u16::from_be_bytes([buf[seg + 5], buf[seg + 6]]) as u32;
            return if w > 0 && h > 0 { Some((w, h)) } else { None };
        }
        i = seg + len;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> (tempfile::TempDir, Config) {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config::from_root(dir.path()).unwrap();
        cfg.ensure_dirs().unwrap();
        (dir, cfg)
    }

    /// 测试用：直接造一个"已完成"的产物（开始 → 回填尺寸 → 提交）。
    fn done(s: &mut Session, kind: &str, w: u32, h: u32, reason: Option<String>) -> AppResult<Artifact> {
        let artifact = s.begin_artifact(kind, w, h, reason)?;
        s.finish_artifact(w, h);
        s.commit_artifact();
        Ok(artifact)
    }

    fn png_bytes() -> Vec<u8> {
        let mut v = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        v.extend_from_slice(&[0, 0, 0, 13, b'I', b'H', b'D', b'R']);
        v.extend_from_slice(&2048u32.to_be_bytes());
        v.extend_from_slice(&1365u32.to_be_bytes());
        v.extend_from_slice(&[8, 6, 0, 0, 0]);
        v
    }

    fn make_session(cfg: &Config, dir: &Path) -> Session {
        let src = dir.join("samples").join("in.png");
        fs::write(&src, png_bytes()).unwrap();
        Session::create(cfg, &src, 2048, 1365).unwrap()
    }

    #[test]
    fn probe_png_dimensions() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.png");
        fs::write(&p, png_bytes()).unwrap();
        assert_eq!(probe_dimensions(&p).unwrap(), (2048, 1365));
    }

    #[test]
    fn probe_jpeg_dimensions() {
        let mut v = vec![0xFF, 0xD8];
        // APP0
        v.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00]);
        // SOF0: len=17, precision=8, h=1365, w=2048, 3 comps
        v.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
        v.extend_from_slice(&1365u16.to_be_bytes());
        v.extend_from_slice(&2048u16.to_be_bytes());
        v.extend_from_slice(&[0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01]);
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.jpg");
        fs::write(&p, v).unwrap();
        assert_eq!(probe_dimensions(&p).unwrap(), (2048, 1365));
    }

    #[test]
    fn probe_rejects_unknown() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.bin");
        fs::write(&p, b"not an image").unwrap();
        assert_eq!(probe_dimensions(&p).unwrap_err().code(), "bad_request");
    }

    #[test]
    fn create_session_layout() {
        let (dir, cfg) = test_config();
        let s = make_session(&cfg, dir.path());
        assert!(s.original.exists());
        assert!(s.artifact_dir().is_dir());
        assert!(s.masks_dir().is_dir());
        assert!(s.crops_dir().is_dir());
        assert_eq!(s.pointer, 0);
        assert_eq!(s.current_path(), s.original);
    }

    #[test]
    fn artifacts_are_numbered_and_pointer_moves() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        let a = done(&mut s, "sr", 2048, 1365, None).unwrap();
        assert_eq!(a.seq, 1);
        assert!(a.path.ends_with("artifacts/01_sr.png"));
        let b = done(&mut s, "retouch", 2048, 1365, Some("磨皮一次".into())).unwrap();
        assert_eq!(b.seq, 2);
        assert_eq!(s.pointer, 2);
        assert_eq!(s.current_path(), b.path);
    }

    #[test]
    fn undo_walks_back_and_stops_at_original() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        done(&mut s, "sr", 2048, 1365, None).unwrap();
        done(&mut s, "retouch", 2048, 1365, None).unwrap();

        assert_eq!(s.undo().unwrap(), s.artifacts[0].path);
        assert_eq!(s.undo().unwrap(), s.original);
        assert_eq!(s.undo().unwrap_err().code(), "conflict");
        // undo 不删文件
        assert_eq!(s.artifacts.len(), 2);
    }

    #[test]
    fn undo_clears_stale_masks() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        fs::write(s.masks_dir().join("skin.png"), b"mask").unwrap();
        done(&mut s, "retouch", 2048, 1365, None).unwrap();
        s.undo().unwrap();
        assert_eq!(
            fs::read_dir(s.masks_dir()).unwrap().count(),
            0,
            "回退后 mask 必须清掉，否则 QC 会拿旧 mask 判新图"
        );
    }

    #[test]
    fn reference_comparability_follows_size() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        assert!(s.reference_is_comparable(), "还在原图时参照可比");

        done(&mut s, "retouch", 2048, 1365, None).unwrap();
        assert!(s.reference_is_comparable(), "同尺寸产物可以和原图比");

        done(&mut s, "upscale", 4096, 2730, None).unwrap();
        assert!(
            !s.reference_is_comparable(),
            "尺寸变了就不能逐像素比，否则 QC 会误报 size_match fail"
        );
    }

    #[test]
    fn boundaries_roundtrip_on_artifact() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        done(&mut s, "upscale", 2048, 1365, None).unwrap();
        assert!(s.current_boundaries().is_none());
        s.set_boundaries(serde_json::json!({"xs": [1024], "ys": [1024]}));
        let got = s.current_boundaries().unwrap();
        assert_eq!(got["xs"][0], 1024);
        let json = s.to_json();
        assert_eq!(json["artifacts"][0]["boundaries"]["ys"][0], 1024);
    }

    #[test]
    fn mask_is_scoped_to_artifact_and_dropped_on_undo() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        done(&mut s, "whiten", 100, 100, None).unwrap();
        let path = s.masks_dir().join("skin.png");
        fs::write(&path, b"mask").unwrap();
        s.set_mask(path.clone());
        assert_eq!(s.current_mask(), Some(path.clone()));
        assert_eq!(
            s.to_json()["artifacts"][0]["mask"],
            path.display().to_string()
        );

        s.undo().unwrap();
        assert!(s.current_mask().is_none(), "undo 清空 masks 后不能再拿旧 mask");
    }

    #[test]
    fn undo_keeps_target_mask_and_drops_newer_ones() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());

        done(&mut s, "whiten", 100, 100, None).unwrap();
        let first = s.masks_dir().join("01_whiten.png");
        fs::write(&first, b"1").unwrap();
        s.set_mask(first.clone());

        done(&mut s, "brighten", 100, 100, None).unwrap();
        let second = s.masks_dir().join("02_brighten.png");
        fs::write(&second, b"2").unwrap();
        s.set_mask(second.clone());
        assert_eq!(s.current_mask(), Some(second.clone()));

        s.undo().unwrap();
        assert_eq!(
            s.current_mask(),
            Some(first),
            "回退后目标产物必须保留自己的 mask，否则 QC 会把整张图当 ROI"
        );
        assert!(!second.exists(), "比指针新的 mask 必须删掉");
        assert_eq!(s.to_json()["artifacts"][1]["mask"], serde_json::Value::Null);
    }

    #[test]
    fn geometry_reset_clears_masks_and_artifacts() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        fs::write(s.masks_dir().join("skin.png"), b"mask").unwrap();
        fs::write(s.crops_dir().join("face0_512.png"), b"crop").unwrap();
        done(&mut s, "sr", 2048, 1365, None).unwrap();
        done(&mut s, "whiten", 2048, 1365, None).unwrap();
        assert_eq!(s.pointer, 2);

        s.reset_geometry().unwrap();

        assert_eq!(s.pointer, 0);
        assert!(s.artifacts.is_empty());
        assert_eq!(fs::read_dir(s.masks_dir()).unwrap().count(), 0);
        assert_eq!(fs::read_dir(s.crops_dir()).unwrap().count(), 0);
        assert_eq!(fs::read_dir(s.artifact_dir()).unwrap().count(), 0);
        assert!(s.original.exists(), "原图不能被几何重置清掉");
    }

    #[test]
    fn meta_is_atomic_and_parses() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        done(&mut s, "sr", 2048, 1365, None).unwrap();
        s.save_meta().unwrap();
        let meta_path = s.dir.join("meta.json");
        assert!(meta_path.exists());
        assert!(!s.dir.join("meta.json.tmp").exists());
        let raw = fs::read_to_string(&meta_path).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(v["width"], 2048);
        assert_eq!(v["pointer"], 1);
        assert_eq!(v["quota"]["changes_limit"], 12);
    }

    #[test]
    fn gate_reject_blocks_changes() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        s.faces = 1;
        s.gate = Some(GateReport {
            verdict: GateVerdict::Reject,
            warnings: vec!["脸太小".into()],
        });
        assert_eq!(
            s.ensure_op_allowed(Op::Whiten, Region::Skin)
                .unwrap_err()
                .code(),
            "gate_rejected"
        );
        // 全局调色和脸无关，门禁拒绝也不该挡。
        assert!(s.ensure_op_allowed(Op::Brighten, Region::All).is_ok());
    }

    #[test]
    fn face_dependent_op_needs_face() {
        let (dir, cfg) = test_config();
        let s = make_session(&cfg, dir.path());
        assert_eq!(
            s.ensure_op_allowed(Op::TeethWhiten, Region::Teeth)
                .unwrap_err()
                .code(),
            "gate_rejected"
        );
        assert!(s.ensure_op_allowed(Op::Whiten, Region::All).is_ok());
        assert_eq!(
            s.ensure_op_allowed(Op::Whiten, Region::Face)
                .unwrap_err()
                .code(),
            "gate_rejected"
        );
    }

    #[test]
    fn pending_artifact_rolls_back_on_drop() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        // 完成一版，再开一个暂存的：断连只能撤回暂存，不能动已完成的。
        let first = done(&mut s, "retouch", 2048, 1365, None).unwrap();
        let staging = s.begin_artifact("upscale", 0, 0, None).unwrap();
        std::fs::write(&staging.path, b"half written").unwrap();

        let store = SessionStore::new();
        let shared = store.insert(s);
        let pending = PendingArtifact::new(shared.clone());
        drop(pending); // 模拟客户端断开，future 被 drop

        let guard = shared.lock().unwrap();
        assert_eq!(guard.pointer, 1, "指针必须原地不动");
        assert_eq!(guard.artifacts.len(), 1, "已完成产物必须保留");
        assert!(guard.staging.is_none(), "暂存产物必须撤掉");
        assert!(!staging.path.exists(), "半成品文件必须删掉");
        assert_eq!(guard.current_path(), first.path, "当前图仍是上一次成功的");
    }

    #[test]
    fn staging_keeps_current_until_committed() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        let first = done(&mut s, "retouch", 2048, 1365, None).unwrap();

        let staging = s.begin_artifact("whiten", 0, 0, None).unwrap();
        assert_eq!(s.pointer, 1, "登记暂存不移动指针");
        assert_eq!(s.artifacts.len(), 1, "暂存不进产物列表");
        assert_eq!(s.current_path(), first.path, "推理期间 current 还是旧图");
        assert_eq!(s.staging_artifact().unwrap().seq, 2);
        assert_eq!(s.to_json()["staging"]["seq"], 2);

        s.finish_artifact(2048, 1365);
        let committed = s.commit_artifact().unwrap();
        assert_eq!(committed.width, 2048);
        assert_eq!(s.pointer, 2);
        assert_eq!(s.current_path(), staging.path);
        assert!(s.to_json()["staging"].is_null());
    }

    #[test]
    fn discard_staging_keeps_pointer_and_removes_files() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        let first = done(&mut s, "retouch", 2048, 1365, None).unwrap();

        let staging = s.begin_artifact("whiten", 0, 0, None).unwrap();
        std::fs::write(&staging.path, b"partial").unwrap();
        let mask = s.masks_dir().join(format!("{:02}_whiten.png", staging.seq));
        std::fs::write(&mask, b"mask").unwrap();
        s.set_mask(mask.clone());

        s.discard_staging().unwrap();
        assert_eq!(s.pointer, 1);
        assert_eq!(s.artifacts.len(), 1);
        assert_eq!(s.current_path(), first.path);
        assert!(!staging.path.exists());
        assert!(!mask.exists(), "暂存的掩膜也要一起删");
        assert_eq!(s.to_json()["staging"], serde_json::Value::Null);
    }

    #[test]
    fn second_begin_while_staging_is_conflict() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        s.begin_artifact("whiten", 0, 0, None).unwrap();
        assert_eq!(
            s.begin_artifact("retouch", 0, 0, None).unwrap_err().code(),
            "conflict"
        );
    }

    #[test]
    fn pending_artifact_survives_when_committed() {
        let (dir, cfg) = test_config();
        let mut s = make_session(&cfg, dir.path());
        s.begin_artifact("retouch", 0, 0, None).unwrap();

        let store = SessionStore::new();
        let shared = store.insert(s);
        let pending = PendingArtifact::new(shared.clone());
        pending.commit();

        let guard = shared.lock().unwrap();
        assert!(
            guard.staging.is_some(),
            "守卫已 commit 就不再回滚，产物由调用方自己提交"
        );
        assert_eq!(guard.pointer, 0, "还没 commit_artifact，指针停在原图");
    }

    #[test]
    fn store_roundtrip() {
        let (dir, cfg) = test_config();
        let s = make_session(&cfg, dir.path());
        let id = s.id.to_string();
        let store = SessionStore::new();
        store.insert(s);
        assert_eq!(store.len(), 1);
        assert!(store.get(&id).is_ok());
        assert_eq!(store.get("not-a-uuid").unwrap_err().code(), "not_found");
    }
}
