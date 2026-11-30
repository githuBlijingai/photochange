//! 守卫：路径白名单、算子白名单、强度钳制、次数配额。
//!
//! 这一层是 agent 与文件系统之间唯一的闸门。原则是**白名单而不是黑名单**：
//! 认不出来的东西一律拒绝，而不是等它出事再拦。

use std::path::{Component, Path, PathBuf};

use serde::Serialize;

use crate::error::{AppError, AppResult};

/// 单张图最多变更类操作次数。
pub const MAX_CHANGES: u32 = 12;
/// 每会话超分次数。
pub const MAX_UPSCALES: u32 = 1;
/// 每会话几何算子（crop / rotate）次数。
pub const MAX_GEOMETRY: u32 = 1;
/// 每会话人脸修复次数。
pub const MAX_RESTORES: u32 = 1;
/// 每会话检查类调用上限（防 agent 靠刷数字试探）。
pub const MAX_CHECKS: u32 = 60;

/// 路径白名单。只允许 `samples/`、`sessions/`、`renders/` 三棵树。
#[derive(Debug, Clone)]
pub struct PathGuard {
    root: PathBuf,
    roots: [PathBuf; 3],
}

impl PathGuard {
    pub fn new(root: &Path, samples: &Path, sessions: &Path, renders: &Path) -> Self {
        let canon = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
        Self {
            root: canon(root),
            roots: [canon(samples), canon(sessions), canon(renders)],
        }
    }

    pub fn allowed_roots(&self) -> [&Path; 3] {
        [&self.roots[0], &self.roots[1], &self.roots[2]]
    }

    /// 解析一个**必须已存在**的输入路径。
    pub fn resolve_existing(&self, raw: &str) -> AppResult<PathBuf> {
        let p = self.absolute(raw)?;
        let canon = match p.canonicalize() {
            Ok(c) => c,
            Err(_) => {
                return Err(AppError::not_found(format!("路径不存在：{raw}")));
            }
        };
        if !self.inside(&canon) {
            return Err(self.deny(raw));
        }
        Ok(canon)
    }

    /// 解析一个**可以尚不存在**的输出路径；父目录必须存在且在白名单内。
    pub fn resolve_output(&self, raw: &str) -> AppResult<PathBuf> {
        let p = self.absolute(raw)?;
        let file_name = p
            .file_name()
            .ok_or_else(|| self.deny(raw))?
            .to_os_string();
        let parent = p.parent().ok_or_else(|| self.deny(raw))?;
        let parent = parent
            .canonicalize()
            .map_err(|_| AppError::not_found(format!("输出目录不存在：{}", parent.display())))?;
        if !self.inside(&parent) {
            return Err(self.deny(raw));
        }
        Ok(parent.join(file_name))
    }

    fn absolute(&self, raw: &str) -> AppResult<PathBuf> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(AppError::bad_request("路径不能为空"));
        }
        let p = PathBuf::from(trimmed);
        let p = if p.is_absolute() {
            p
        } else {
            self.root.join(p)
        };
        // `..` 一律拒绝：不依赖目标是否存在，行为可预测。
        if p.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(self.deny(raw));
        }
        Ok(p)
    }

    fn inside(&self, p: &Path) -> bool {
        self.roots.iter().any(|root| p.starts_with(root))
    }

    fn deny(&self, raw: &str) -> AppError {
        AppError::PathNotAllowed {
            message: format!("路径不在白名单内：{raw}"),
        }
    }
}

/// 允许的局部算子。共 21 个；`restore` 不在白名单里，它走独立的 `/restore` 端点。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Op {
    // 影调
    Brighten,
    Curve,
    Levels,
    Contrast,
    Dodge,
    Burn,
    // 色彩
    Saturate,
    Temperature,
    Tint,
    Hsl,
    Whiten,
    // 质感
    Clarity,
    Texture,
    Sharpen,
    Denoise,
    Smooth,
    BlemishRemove,
    // 局部
    TeethWhiten,
    EyeBrighten,
    // 几何
    Crop,
    Rotate,
}

impl Op {
    pub const ALL: [Op; 21] = [
        Op::Brighten,
        Op::Curve,
        Op::Levels,
        Op::Contrast,
        Op::Dodge,
        Op::Burn,
        Op::Saturate,
        Op::Temperature,
        Op::Tint,
        Op::Hsl,
        Op::Whiten,
        Op::Clarity,
        Op::Texture,
        Op::Sharpen,
        Op::Denoise,
        Op::Smooth,
        Op::BlemishRemove,
        Op::TeethWhiten,
        Op::EyeBrighten,
        Op::Crop,
        Op::Rotate,
    ];

    pub fn parse(raw: &str) -> AppResult<Op> {
        let key = raw.trim().to_ascii_lowercase();
        Op::ALL
            .iter()
            .copied()
            .find(|op| op.as_str() == key)
            .ok_or_else(|| AppError::OpNotAllowed {
                message: format!("不在算子白名单内的操作：{raw}"),
            })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Op::Brighten => "brighten",
            Op::Curve => "curve",
            Op::Levels => "levels",
            Op::Contrast => "contrast",
            Op::Dodge => "dodge",
            Op::Burn => "burn",
            Op::Saturate => "saturate",
            Op::Temperature => "temperature",
            Op::Tint => "tint",
            Op::Hsl => "hsl",
            Op::Whiten => "whiten",
            Op::Clarity => "clarity",
            Op::Texture => "texture",
            Op::Sharpen => "sharpen",
            Op::Denoise => "denoise",
            Op::Smooth => "smooth",
            Op::BlemishRemove => "blemish_remove",
            Op::TeethWhiten => "teeth_whiten",
            Op::EyeBrighten => "eye_brighten",
            Op::Crop => "crop",
            Op::Rotate => "rotate",
        }
    }

    /// 几何算子会改画布：执行后必须清空 masks 与后续产物。
    pub fn is_geometry(self) -> bool {
        matches!(self, Op::Crop | Op::Rotate)
    }

    /// 依赖人脸部件的算子。会话里没有人脸时直接拒绝，不要等模型报错。
    pub fn requires_face(self) -> bool {
        matches!(self, Op::TeethWhiten | Op::EyeBrighten)
    }

    /// 已经能真实执行的算子。
    ///
    /// 不在其中的不是"静默空转"，而是 501：`blemish_remove` 依赖 RetouchNet 的
    /// inpaint，`crop` / `rotate` 是几何算子——都留到后续阶段。这里先拦，避免
    /// 白白消耗变更配额。
    pub fn implemented(self) -> bool {
        !matches!(self, Op::BlemishRemove | Op::Crop | Op::Rotate)
    }

    /// 色温/色调用 [-1,1]，其余算子统一 [0,1]。
    pub fn signed(self) -> bool {
        matches!(self, Op::Temperature | Op::Tint)
    }

    /// 没传 strength 时的默认值。美白 0.35 是阶段 6 与用户逐项确认过的。
    pub fn default_strength(self) -> f64 {
        match self {
            Op::Whiten => 0.35,
            Op::Temperature | Op::Tint => 0.0,
            _ => 0.5,
        }
    }
}

/// 算子作用区域。坐标一律归一化到 [0,1]。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Region {
    Skin,
    Face,
    Teeth,
    EyeWhite,
    Lips,
    All,
    Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
    },
}

impl Region {
    pub fn parse(raw: &str) -> AppResult<Region> {
        let s = raw.trim();
        let lower = s.to_ascii_lowercase();
        let region = match lower.as_str() {
            "skin" => Region::Skin,
            "face" => Region::Face,
            "teeth" => Region::Teeth,
            "eye_white" | "eyewhite" => Region::EyeWhite,
            "lips" => Region::Lips,
            "all" => Region::All,
            _ => {
                if let Some(rest) = lower.strip_prefix("box:") {
                    let nums: Vec<f64> =
                        rest.split(',').filter_map(|v| v.trim().parse().ok()).collect();
                    if nums.len() != 4 {
                        return Err(AppError::bad_request_hint(
                            format!("box 区域需要 4 个数字：{raw}"),
                            "格式 box:x,y,w,h，坐标归一化到 0..1",
                        ));
                    }
                    Region::Rect {
                        x: nums[0],
                        y: nums[1],
                        w: nums[2],
                        h: nums[3],
                    }
                } else {
                    return Err(AppError::bad_request_hint(
                        format!("未知区域：{raw}"),
                        "可用：skin / face / teeth / eye_white / lips / all / box:x,y,w,h",
                    ));
                }
            }
        };
        region.validate()?;
        Ok(region)
    }

    pub fn validate(self) -> AppResult<()> {
        if let Region::Rect { x, y, w, h } = self {
            let ok = [x, y, w, h].iter().all(|v| v.is_finite())
                && *&(w > 0.0 && h > 0.0)
                && x >= -1e-6
                && y >= -1e-6
                && x + w <= 1.0 + 1e-6
                && y + h <= 1.0 + 1e-6;
            if !ok {
                return Err(AppError::bad_request_hint(
                    format!("box 区域越界：x={x} y={y} w={w} h={h}"),
                    "要求 0 <= x, y 且 x+w <= 1、y+h <= 1",
                ));
            }
        }
        Ok(())
    }

    /// 传给 worker 的规范化字符串。
    pub fn as_str(self) -> String {
        match self {
            Region::Skin => "skin".into(),
            Region::Face => "face".into(),
            Region::Teeth => "teeth".into(),
            Region::EyeWhite => "eye_white".into(),
            Region::Lips => "lips".into(),
            Region::All => "all".into(),
            Region::Rect { x, y, w, h } => format!("box:{x},{y},{w},{h}"),
        }
    }

    /// 这个区域是否依赖人脸。依赖人脸的算子要过 gate；全局调色不该被门禁挡住。
    pub fn needs_face(self) -> bool {
        !matches!(self, Region::All | Region::Rect { .. })
    }
}

/// 多脸图里操作哪张脸。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceSelector {
    /// 最大的人脸（默认）。
    Auto,
    All,
    Index(usize),
}

impl FaceSelector {
    pub fn parse(raw: &str) -> AppResult<FaceSelector> {
        let s = raw.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("auto") {
            return Ok(FaceSelector::Auto);
        }
        if s.eq_ignore_ascii_case("all") {
            return Ok(FaceSelector::All);
        }
        match s.parse::<usize>() {
            Ok(i) => Ok(FaceSelector::Index(i)),
            Err(_) => Err(AppError::bad_request_hint(
                format!("人脸选择参数不合法：{raw}"),
                "可用：auto（默认，最大脸）/ all / 序号 0,1,2...",
            )),
        }
    }
}

/// 强度钳制。非法输入不报错，先兜成 0 再钳，agent 传脏值不应该炸整条链。
pub fn clamp_strength(v: f64) -> f64 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

/// 色温/色调的带符号强度。
pub fn clamp_signed(v: f64) -> f64 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(-1.0, 1.0)
    }
}

/// 按算子类型选钳制范围：只有色温/色调允许负数。
pub fn clamp_for_op(op: Op, v: f64) -> f64 {
    if op.signed() {
        clamp_signed(v)
    } else {
        clamp_strength(v)
    }
}

/// 曲线控制点校验：最多 8 个点，x 必须严格递增且在 [0,1]。
pub fn validate_curve(points: &[(f64, f64)]) -> AppResult<()> {
    if points.is_empty() {
        return Err(AppError::bad_request("curve 至少要 1 个控制点"));
    }
    if points.len() > 8 {
        return Err(AppError::bad_request_hint(
            format!("curve 最多 8 个控制点，收到 {}", points.len()),
            "把曲线简化到 8 个点以内",
        ));
    }
    let mut prev_x = -f64::INFINITY;
    for (x, y) in points {
        if !x.is_finite() || !y.is_finite() || !(0.0..=1.0).contains(x) || !(0.0..=1.0).contains(y)
        {
            return Err(AppError::bad_request(format!(
                "curve 控制点必须落在 [0,1]：({x}, {y})"
            )));
        }
        if *x <= prev_x {
            return Err(AppError::bad_request(
                "curve 控制点的 x 必须严格递增",
            ));
        }
        prev_x = *x;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct QuotaSnapshot {
    pub changes_used: u32,
    pub changes_limit: u32,
    pub upscales_used: u32,
    pub upscales_limit: u32,
    pub geometry_used: u32,
    pub geometry_limit: u32,
    pub restores_used: u32,
    pub restores_limit: u32,
    pub checks_used: u32,
    pub checks_limit: u32,
}

/// 会话级配额。
#[derive(Debug, Clone, Copy, Default)]
pub struct Quota {
    changes: u32,
    upscales: u32,
    geometry: u32,
    restores: u32,
    checks: u32,
}

impl Quota {
    pub fn new() -> Self {
        Self::default()
    }

    /// 变更类操作（几何算子同时占变更与几何两个额度）。
    pub fn spend_change(&mut self, op: Op) -> AppResult<()> {
        if self.changes >= MAX_CHANGES {
            return Err(AppError::QuotaExceeded {
                message: format!("本会话变更操作已达上限 {MAX_CHANGES} 次"),
                hint: Some("先 undo 或换一张图，不要靠试错消耗配额".into()),
            });
        }
        if op.is_geometry() {
            self.spend_geometry()?;
        }
        self.changes += 1;
        Ok(())
    }

    /// 一键精修：整条链路只算一次变更。
    ///
    /// 链路内部的磨皮/美白不再单独扣额度——它们不是独立的用户操作，失败时由
    /// `refund_oneclick` 一次性退还。
    pub fn spend_oneclick(&mut self) -> AppResult<()> {
        self.spend_change_raw()
    }

    pub fn refund_oneclick(&mut self) {
        self.changes = self.changes.saturating_sub(1);
    }

    /// oneclick 内部的超分只占"超分 1 次/图"这个额度，不重复计变更。
    pub fn spend_upscale_slot(&mut self) -> AppResult<()> {
        if self.upscales >= MAX_UPSCALES {
            return Err(AppError::QuotaExceeded {
                message: "每张图只允许超分 1 次".into(),
                hint: Some("超分只在输入长边明显不足时做一次".into()),
            });
        }
        self.upscales += 1;
        Ok(())
    }

    pub fn refund_upscale_slot(&mut self) {
        self.upscales = self.upscales.saturating_sub(1);
    }

    pub fn spend_upscale(&mut self) -> AppResult<()> {
        if self.upscales >= MAX_UPSCALES {
            return Err(AppError::QuotaExceeded {
                message: "每张图只允许超分 1 次".into(),
                hint: Some("超分只在输入长边明显不足时做一次".into()),
            });
        }
        self.spend_change_raw()?;
        self.upscales += 1;
        Ok(())
    }

    pub fn spend_geometry(&mut self) -> AppResult<()> {
        if self.geometry >= MAX_GEOMETRY {
            return Err(AppError::QuotaExceeded {
                message: "每张图只允许 1 次几何变换（crop / rotate）".into(),
                hint: Some("几何变换会清空 masks 与后续产物，请一次定好".into()),
            });
        }
        self.geometry += 1;
        Ok(())
    }

    pub fn spend_restore(&mut self) -> AppResult<()> {
        if self.restores >= MAX_RESTORES {
            return Err(AppError::QuotaExceeded {
                message: "每张图只允许 1 次人脸修复".into(),
                hint: Some("生成式修复不可反复试".into()),
            });
        }
        self.spend_change_raw()?;
        self.restores += 1;
        Ok(())
    }

    /// 检查类调用不计变更配额，但有总量上限。
    pub fn spend_check(&mut self) -> AppResult<()> {
        if self.checks >= MAX_CHECKS {
            return Err(AppError::QuotaExceeded {
                message: format!("本会话检查类调用已达上限 {MAX_CHECKS} 次"),
                hint: Some("检查是免费的，但不是无限的".into()),
            });
        }
        self.checks += 1;
        Ok(())
    }

    /// 请求失败时退还变更配额。
    ///
    /// 配额的本意是限制"改图次数"，不是惩罚"参数写错"。worker 在参数校验阶段
    /// 报错（比如 hsl 缺 shift、区域为空）时没有产物，这次尝试不该占额度。
    pub fn refund_change(&mut self, op: Op) {
        self.changes = self.changes.saturating_sub(1);
        if op.is_geometry() {
            self.geometry = self.geometry.saturating_sub(1);
        }
    }

    /// 人脸修复失败时退还（它同时占变更与修复两个额度）。
    pub fn refund_restore(&mut self) {
        self.changes = self.changes.saturating_sub(1);
        self.restores = self.restores.saturating_sub(1);
    }

    /// 超分失败时退还（它同时占变更与超分两个额度）。
    pub fn refund_upscale(&mut self) {
        self.changes = self.changes.saturating_sub(1);
        self.upscales = self.upscales.saturating_sub(1);
    }

    fn spend_change_raw(&mut self) -> AppResult<()> {
        if self.changes >= MAX_CHANGES {
            return Err(AppError::QuotaExceeded {
                message: format!("本会话变更操作已达上限 {MAX_CHANGES} 次"),
                hint: Some("先 undo 或换一张图，不要靠试错消耗配额".into()),
            });
        }
        self.changes += 1;
        Ok(())
    }

    pub fn snapshot(&self) -> QuotaSnapshot {
        QuotaSnapshot {
            changes_used: self.changes,
            changes_limit: MAX_CHANGES,
            upscales_used: self.upscales,
            upscales_limit: MAX_UPSCALES,
            geometry_used: self.geometry,
            geometry_limit: MAX_GEOMETRY,
            restores_used: self.restores,
            restores_limit: MAX_RESTORES,
            checks_used: self.checks,
            checks_limit: MAX_CHECKS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guard_project() -> (tempfile::TempDir, PathGuard) {
        let dir = tempfile::tempdir().unwrap();
        for name in ["samples", "sessions", "renders"] {
            std::fs::create_dir_all(dir.path().join(name)).unwrap();
        }
        std::fs::write(dir.path().join("samples/a.png"), b"x").unwrap();
        let root = dir.path().canonicalize().unwrap();
        let g = PathGuard::new(
            &root,
            &root.join("samples"),
            &root.join("sessions"),
            &root.join("renders"),
        );
        (dir, g)
    }

    #[test]
    fn allows_whitelisted_input() {
        let (dir, g) = guard_project();
        let path = dir.path().join("samples/a.png");
        let got = g.resolve_existing(path.to_str().unwrap()).unwrap();
        assert!(got.ends_with("samples/a.png"));
    }

    #[test]
    fn rejects_outside_whitelist() {
        let (dir, g) = guard_project();
        std::fs::write(dir.path().join("secret.txt"), b"x").unwrap();
        let err = g
            .resolve_existing(dir.path().join("secret.txt").to_str().unwrap())
            .unwrap_err();
        assert_eq!(err.code(), "path_not_allowed");
    }

    #[test]
    fn rejects_traversal_and_abs_escape() {
        let (_dir, g) = guard_project();
        assert_eq!(
            g.resolve_existing("samples/../../etc/passwd").unwrap_err().code(),
            "path_not_allowed"
        );
        assert!(g.resolve_existing("/etc/passwd").is_err());
    }

    #[test]
    fn rejects_empty_path() {
        let (_dir, g) = guard_project();
        assert_eq!(g.resolve_existing("  ").unwrap_err().code(), "bad_request");
    }

    #[test]
    fn resolves_output_in_sessions() {
        let (dir, g) = guard_project();
        let target = dir.path().join("sessions").join("new.png");
        let got = g.resolve_output(target.to_str().unwrap()).unwrap();
        assert!(got.starts_with(dir.path().canonicalize().unwrap().join("sessions")));
    }

    #[test]
    fn rejects_output_with_parent_dir() {
        let (dir, g) = guard_project();
        let bad = dir
            .path()
            .join("sessions")
            .join("..")
            .join("samples")
            .join("x.png");
        assert_eq!(
            g.resolve_output(bad.to_str().unwrap()).unwrap_err().code(),
            "path_not_allowed"
        );
    }

    #[test]
    fn strength_is_clamped() {
        assert_eq!(clamp_strength(0.37), 0.37);
        assert_eq!(clamp_strength(-3.0), 0.0);
        assert_eq!(clamp_strength(9.0), 1.0);
        assert_eq!(clamp_strength(f64::NAN), 0.0);
    }

    #[test]
    fn op_whitelist_has_21_and_roundtrips() {
        assert_eq!(Op::ALL.len(), 21);
        for op in Op::ALL {
            assert_eq!(Op::parse(op.as_str()).unwrap(), op);
        }
        assert_eq!(Op::parse("restore").unwrap_err().code(), "op_not_allowed");
        assert_eq!(Op::parse("rm -rf").unwrap_err().code(), "op_not_allowed");
    }

    #[test]
    fn implemented_ops_are_explicit() {
        let implemented = Op::ALL.iter().filter(|op| op.implemented()).count();
        assert_eq!(implemented, 18, "牙齿/眼白上线后开放 18 个算子");
        for op in [Op::BlemishRemove, Op::Crop, Op::Rotate] {
            assert!(!op.implemented(), "{} 属于后续阶段", op.as_str());
        }
        assert!(Op::Whiten.implemented());
        assert!(Op::Clarity.implemented());
        assert!(Op::TeethWhiten.implemented());
        assert!(Op::EyeBrighten.implemented());
    }

    #[test]
    fn signed_strength_only_for_temperature_and_tint() {
        assert_eq!(clamp_for_op(Op::Temperature, -0.8), -0.8);
        assert_eq!(clamp_for_op(Op::Temperature, 3.0), 1.0);
        assert_eq!(clamp_for_op(Op::Tint, -3.0), -1.0);
        assert_eq!(clamp_for_op(Op::Brighten, -0.8), 0.0);
        assert_eq!(clamp_for_op(Op::Whiten, 9.0), 1.0);
        assert!(Op::Temperature.signed() && Op::Tint.signed());
        assert!(!Op::Whiten.signed());
    }

    #[test]
    fn default_strengths_are_confirmed_values() {
        assert_eq!(Op::Whiten.default_strength(), 0.35);
        assert_eq!(Op::Temperature.default_strength(), 0.0);
        assert_eq!(Op::Brighten.default_strength(), 0.5);
    }

    #[test]
    fn region_serialization_and_face_requirement() {
        assert_eq!(Region::Skin.as_str(), "skin");
        assert_eq!(Region::EyeWhite.as_str(), "eye_white");
        assert_eq!(
            Region::Rect {
                x: 0.1,
                y: 0.2,
                w: 0.3,
                h: 0.4
            }
            .as_str(),
            "box:0.1,0.2,0.3,0.4"
        );
        assert!(Region::Skin.needs_face());
        assert!(Region::Face.needs_face());
        assert!(!Region::All.needs_face());
        assert!(!Region::Rect {
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 1.0
        }
        .needs_face());
    }

    #[test]
    fn geometry_and_face_flags() {
        assert!(Op::Crop.is_geometry());
        assert!(Op::Rotate.is_geometry());
        assert!(!Op::Whiten.is_geometry());
        assert!(Op::TeethWhiten.requires_face());
        assert!(!Op::Brighten.requires_face());
    }

    #[test]
    fn region_parsing() {
        assert_eq!(Region::parse("skin").unwrap(), Region::Skin);
        assert_eq!(Region::parse("eye_white").unwrap(), Region::EyeWhite);
        assert!(Region::parse("box:0.1,0.2,0.3,0.4").is_ok());
        assert_eq!(Region::parse("box:0.9,0.9,0.5,0.5").unwrap_err().code(), "bad_request");
        assert_eq!(Region::parse("nope").unwrap_err().code(), "bad_request");
    }

    #[test]
    fn face_selector_parsing() {
        assert_eq!(FaceSelector::parse("").unwrap(), FaceSelector::Auto);
        assert_eq!(FaceSelector::parse("auto").unwrap(), FaceSelector::Auto);
        assert_eq!(FaceSelector::parse("all").unwrap(), FaceSelector::All);
        assert_eq!(FaceSelector::parse("2").unwrap(), FaceSelector::Index(2));
        assert!(FaceSelector::parse("xx").is_err());
    }

    #[test]
    fn curve_validation() {
        assert!(validate_curve(&[(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)]).is_ok());
        assert!(validate_curve(&[]).is_err());
        assert!(validate_curve(&[(0.5, 0.5), (0.4, 0.6)]).is_err());
        let nine: Vec<(f64, f64)> = (0..9).map(|i| (i as f64 / 10.0, 0.5)).collect();
        assert!(validate_curve(&nine).is_err());
    }

    #[test]
    fn quota_change_limit() {
        let mut q = Quota::new();
        for _ in 0..MAX_CHANGES {
            q.spend_change(Op::Brighten).unwrap();
        }
        assert_eq!(
            q.spend_change(Op::Brighten).unwrap_err().code(),
            "quota_exceeded"
        );
    }

    #[test]
    fn quota_upscale_once() {
        let mut q = Quota::new();
        q.spend_upscale().unwrap();
        assert_eq!(q.spend_upscale().unwrap_err().code(), "quota_exceeded");
    }

    #[test]
    fn quota_geometry_once_and_counts_as_change() {
        let mut q = Quota::new();
        q.spend_change(Op::Crop).unwrap();
        assert_eq!(
            q.spend_change(Op::Rotate).unwrap_err().code(),
            "quota_exceeded"
        );
        assert_eq!(q.snapshot().changes_used, 1);
        assert_eq!(q.snapshot().geometry_used, 1);
    }

    #[test]
    fn quota_restore_once() {
        let mut q = Quota::new();
        q.spend_restore().unwrap();
        assert_eq!(q.spend_restore().unwrap_err().code(), "quota_exceeded");
        assert_eq!(q.snapshot().changes_used, 1);
    }

    #[test]
    fn quota_refund_on_failure() {
        let mut q = Quota::new();
        q.spend_change(Op::Brighten).unwrap();
        q.refund_change(Op::Brighten);
        assert_eq!(q.snapshot().changes_used, 0);

        q.spend_upscale().unwrap();
        q.refund_upscale();
        assert_eq!(q.snapshot().changes_used, 0);
        assert_eq!(q.snapshot().upscales_used, 0);

        // 几何算子失败要同时退还两个额度。
        q.spend_change(Op::Crop).unwrap();
        q.refund_change(Op::Crop);
        assert_eq!(q.snapshot().changes_used, 0);
        assert_eq!(q.snapshot().geometry_used, 0);

        // 退到底也不能下溢。
        q.refund_change(Op::Crop);
        q.refund_upscale();
        assert_eq!(q.snapshot().changes_used, 0);
    }

    #[test]
    fn quota_checks_are_separate() {
        let mut q = Quota::new();
        for _ in 0..MAX_CHECKS {
            q.spend_check().unwrap();
        }
        assert_eq!(q.spend_check().unwrap_err().code(), "quota_exceeded");
        assert_eq!(q.snapshot().changes_used, 0);
        q.spend_change(Op::Brighten).unwrap();
    }
}
