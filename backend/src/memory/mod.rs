//! 记忆门面：写入、查询、统计、回滚。
//!
//! 三层记忆里，这一层只负责"任务记忆 + 长期经验"；工作记忆仍在 `sessions/`。
//! 设计约束见 `docs/` 与 PLAN 第 12 节：客观事实自动写，主观判断由 agent 补。

pub mod hints;
pub mod store;

use std::path::PathBuf;
use std::sync::Mutex;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use crate::error::{AppError, AppResult};
use hints::{build, HintsResponse, VersionCtx};
use store::{Db, Fingerprint, Rule, Store};

/// 经验绑定的模型集版本；换模型后旧经验自动降级。
pub const MODEL_SET_VERSION: &str = env!("CARGO_PKG_VERSION");
/// 经验绑定的 QC 阈值版本；标定阈值后改这里，旧经验立刻失效。
pub const QC_VERSION: &str = "2026-11-27";

pub struct Memory {
    store: Store,
    db: Mutex<Db>,
    ctx: VersionCtx,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RecordReq {
    /// 图指纹（phash）。有就更新任务记忆。
    #[serde(default)]
    pub fingerprint: Option<String>,
    #[serde(default)]
    pub image_id: Option<String>,
    /// 本次动作对应的算子或 "oneclick"。
    pub op: String,
    #[serde(default)]
    pub params: Value,
    /// pass / warn / fail
    #[serde(default = "default_outcome")]
    pub outcome: String,
    pub success: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub qc: Option<Value>,
    #[serde(default)]
    pub identity_cosine: Option<f64>,
}

fn default_outcome() -> String {
    "unknown".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct RecordOutcome {
    pub recorded: bool,
    pub record_id: String,
    pub rule_id: Option<String>,
    pub rule_n: Option<u32>,
    pub confidence: Option<f64>,
}

impl Memory {
    pub fn open(root: impl Into<PathBuf>) -> AppResult<Self> {
        Self::open_with_versions(root, MODEL_SET_VERSION, QC_VERSION)
    }

    pub fn open_with_versions(
        root: impl Into<PathBuf>,
        model_set: impl Into<String>,
        qc_version: impl Into<String>,
    ) -> AppResult<Self> {
        let store = Store::new(root);
        store.ensure()?;
        let db = store.load();
        tracing::info!(
            root = %store.root().display(),
            rules = db.rules.len(),
            fingerprints = db.fingerprints.len(),
            "记忆库已加载"
        );
        Ok(Self {
            store,
            db: Mutex::new(db),
            ctx: VersionCtx {
                model_set: model_set.into(),
                qc_version: qc_version.into(),
            },
        })
    }

    pub fn root(&self) -> &std::path::Path {
        self.store.root()
    }

    /// 查提示。会自增命中计数并落盘，所以是 `&self` 但内部要写。
    pub fn hints(&self, phash: Option<&str>, tags: &[String]) -> AppResult<HintsResponse> {
        let mut db = self.db.lock().expect("memory poisoned");
        let response = build(&db, phash, tags, &self.ctx);
        db.hints_served += 1;
        if response.available {
            db.hints_hit += 1;
        }
        self.store.save(&db)?;
        Ok(response)
    }

    /// 记录一次任务结果：追加任务行、更新指纹、累加经验。
    pub fn record(&self, req: RecordReq) -> AppResult<RecordOutcome> {
        let now = Utc::now().to_rfc3339();
        let record_id = Uuid::new_v4().to_string();
        let tags = hints::normalize(&req.tags);

        let mut db = self.db.lock().expect("memory poisoned");

        // 任务行先落盘：即使后面算规则出错，也有据可查。
        let task = json!({
            "id": record_id,
            "ts": now,
            "image_id": req.image_id,
            "fingerprint": req.fingerprint,
            "op": req.op,
            "params": req.params,
            "outcome": req.outcome,
            "success": req.success,
            "tags": tags,
            "reason": req.reason,
            "qc": req.qc,
            "identity_cosine": req.identity_cosine,
            "model_set": self.ctx.model_set,
            "qc_version": self.ctx.qc_version,
        });
        self.store.append_task(&task)?;

        // 任务记忆：同图/同人
        if let Some(key) = req.fingerprint.as_deref() {
            if !key.trim().is_empty() {
                let entry = db
                    .fingerprints
                    .entry(key.to_string())
                    .or_insert_with(|| Fingerprint {
                        key: key.to_string(),
                        kind: "image".to_string(),
                        width: 0,
                        height: 0,
                        first_seen: now.clone(),
                        last_seen: now.clone(),
                        uses: 0,
                        last_params: None,
                        last_outcome: None,
                        last_qc: None,
                    });
                entry.uses += 1;
                entry.last_seen = now.clone();
                entry.last_params = Some(req.params.clone());
                entry.last_outcome = Some(req.outcome.clone());
                entry.last_qc = req.qc.clone();
            }
        }

        // 长期经验：同 tags + 同 action 累加，不做模糊匹配
        let mut outcome = RecordOutcome {
            recorded: true,
            record_id,
            rule_id: None,
            rule_n: None,
            confidence: None,
        };

        if !tags.is_empty() {
            let action_key = serde_json::to_string(&req.params)?;
            let existing_index = db.rules.iter().position(|rule| {
                hints::normalize(&rule.tags) == tags
                    && serde_json::to_string(&rule.action).map(|k| k == action_key).unwrap_or(false)
            });

            let rule = match existing_index {
                Some(index) => {
                    let rule = &mut db.rules[index];
                    rule.n += 1;
                    if req.success {
                        rule.success += 1;
                    } else {
                        rule.fail += 1;
                    }
                    rule.updated_at = now.clone();
                    rule
                }
                None => {
                    db.rules.push(Rule {
                        id: format!("rule_{}", &Uuid::new_v4().to_string()[..8]),
                        tags: tags.clone(),
                        action: req.params.clone(),
                        n: 1,
                        success: u32::from(req.success),
                        fail: u32::from(!req.success),
                        model_set: self.ctx.model_set.clone(),
                        qc_version: self.ctx.qc_version.clone(),
                        created_at: now.clone(),
                        updated_at: now.clone(),
                        note: req.reason.clone(),
                    });
                    db.rules.last_mut().expect("just pushed")
                }
            };

            outcome.rule_id = Some(rule.id.clone());
            outcome.rule_n = Some(rule.n);
            outcome.confidence = Some(rule.confidence());
        }

        self.store.save(&db)?;
        Ok(outcome)
    }

    pub fn stats(&self) -> AppResult<Value> {
        let db = self.db.lock().expect("memory poisoned");
        let mut tag_counts: std::collections::BTreeMap<String, u32> = Default::default();
        for rule in &db.rules {
            for tag in &rule.tags {
                *tag_counts.entry(tag.clone()).or_default() += 1;
            }
        }
        let mut top_tags: Vec<(String, u32)> = tag_counts.into_iter().collect();
        top_tags.sort_by(|a, b| b.1.cmp(&a.1));
        top_tags.truncate(10);

        let hit_rate = if db.hints_served == 0 {
            0.0
        } else {
            db.hints_hit as f64 / db.hints_served as f64
        };

        Ok(json!({
            "rules": db.rules.len(),
            "fingerprints": db.fingerprints.len(),
            "tasks": self.store.task_count(),
            "hints_served": db.hints_served,
            "hints_hit": db.hints_hit,
            "hit_rate": (hit_rate * 1000.0).round() / 1000.0,
            "top_tags": top_tags.iter().map(|(t, c)| json!({"tag": t, "rules": c})).collect::<Vec<_>>(),
            "model_set": self.ctx.model_set,
            "qc_version": self.ctx.qc_version,
            "fingerprint_bytes": self.store.fingerprint_bytes(),
        }))
    }

    /// 回滚单条：坏经验立刻止血。规则和指纹都支持按 id 删。
    pub fn rollback(&self, id: &str) -> AppResult<Value> {
        let mut db = self.db.lock().expect("memory poisoned");
        let before_rules = db.rules.len();
        db.rules.retain(|rule| rule.id != id);
        let removed_rule = db.rules.len() != before_rules;

        let removed_fingerprint = db.fingerprints.remove(id).is_some();

        if !removed_rule && !removed_fingerprint {
            return Err(AppError::not_found(format!("记忆库里没有这个 id：{id}")));
        }

        self.store.save(&db)?;
        Ok(json!({
            "deleted": if removed_rule { "rule" } else { "fingerprint" },
            "id": id,
            "remaining_rules": db.rules.len(),
            "remaining_fingerprints": db.fingerprints.len(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(dir: &std::path::Path) -> Memory {
        Memory::open_with_versions(dir, "m1", "q1").unwrap()
    }

    fn record(mem: &Memory, tags: &[&str], success: bool) {
        mem.record(RecordReq {
            fingerprint: Some("ph1".into()),
            image_id: Some("img1".into()),
            op: "op".into(),
            params: json!({"op": "retouch", "degree": 0.5}),
            outcome: if success { "pass".into() } else { "fail".into() },
            success,
            tags: tags.iter().map(|t| t.to_string()).collect(),
            reason: Some("测试".into()),
            qc: None,
            identity_cosine: None,
        })
        .unwrap();
    }

    #[test]
    fn cold_start_then_accumulate() {
        let dir = tempfile::tempdir().unwrap();
        let mem = memory(dir.path());

        let first = mem.hints(None, &[]).unwrap();
        assert!(!first.available);
        assert!(first.cold_start);

        record(&mem, &["oversmooth_fail"], true);
        let hint = mem.hints(None, &["oversmooth_fail".into()]).unwrap();
        assert!(hint.available);
        assert!(hint.hints[0].advisory_only, "n=1 只能参考");

        record(&mem, &["oversmooth_fail"], true);
        record(&mem, &["oversmooth_fail"], true);
        let hint = mem.hints(None, &["oversmooth_fail".into()]).unwrap();
        assert!(!hint.hints[0].advisory_only, "n=3 可以推荐");
        assert_eq!(hint.hints[0].n, 3);
    }

    #[test]
    fn fingerprint_upsert() {
        let dir = tempfile::tempdir().unwrap();
        let mem = memory(dir.path());
        record(&mem, &[], true);
        record(&mem, &[], false);

        let hint = mem.hints(Some("ph1"), &[]).unwrap();
        assert!(hint.available);
        assert_eq!(hint.hints[0].kind, "fingerprint");
        assert_eq!(hint.hints[0].n, 2);
        assert_eq!(hint.hints[0].suggest.as_ref().unwrap()["degree"], 0.5);
    }

    #[test]
    fn version_bump_downgrades_old_rules() {
        let dir = tempfile::tempdir().unwrap();
        {
            let mem = memory(dir.path());
            for _ in 0..4 {
                record(&mem, &["t"], true);
            }
        }
        let newer = Memory::open_with_versions(dir.path(), "m2", "q1").unwrap();
        let hint = newer.hints(None, &["t".into()]).unwrap();
        assert!(hint.hints[0].advisory_only);
        assert!(hint.hints[0].reason.as_deref().unwrap().contains("旧版本"));
    }

    #[test]
    fn rollback_removes_rule() {
        let dir = tempfile::tempdir().unwrap();
        let mem = memory(dir.path());
        let outcome = mem
            .record(RecordReq {
                fingerprint: None,
                image_id: None,
                op: "op".into(),
                params: json!({"op": "whiten"}),
                outcome: "fail".into(),
                success: false,
                tags: vec!["bad".into()],
                reason: None,
                qc: None,
                identity_cosine: None,
            })
            .unwrap();
        let id = outcome.rule_id.unwrap();

        let deleted = mem.rollback(&id).unwrap();
        assert_eq!(deleted["deleted"], "rule");
        assert_eq!(deleted["remaining_rules"], 0);
        assert_eq!(mem.rollback(&id).unwrap_err().code(), "not_found");
    }

    #[test]
    fn rollback_removes_fingerprint() {
        let dir = tempfile::tempdir().unwrap();
        let mem = memory(dir.path());
        record(&mem, &[], true);
        let deleted = mem.rollback("ph1").unwrap();
        assert_eq!(deleted["deleted"], "fingerprint");
        assert!(!mem.hints(Some("ph1"), &[]).unwrap().available);
    }

    #[test]
    fn persists_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        {
            let mem = memory(dir.path());
            record(&mem, &["persist"], true);
        }
        let mem = memory(dir.path());
        let stats = mem.stats().unwrap();
        assert_eq!(stats["rules"], 1);
        assert_eq!(stats["fingerprints"], 1);
        assert_eq!(stats["tasks"], 1);
    }

    #[test]
    fn stats_counts_hits() {
        let dir = tempfile::tempdir().unwrap();
        let mem = memory(dir.path());
        mem.hints(None, &[]).unwrap();
        assert_eq!(mem.stats().unwrap()["hints_hit"], 0);

        record(&mem, &["t"], true);
        mem.hints(None, &["t".into()]).unwrap();
        let stats = mem.stats().unwrap();
        assert_eq!(stats["hints_served"], 2);
        assert_eq!(stats["hints_hit"], 1);
    }

    #[test]
    fn tasks_file_has_no_image_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let mem = memory(dir.path());
        record(&mem, &["t"], true);
        let raw = std::fs::read_to_string(dir.path().join("tasks.jsonl")).unwrap();
        assert!(!raw.contains("base64"));
        assert!(raw.contains("\"op\":\"op\""));
        // 记忆库里不能出现 sessions 的绝对路径
        assert!(!raw.contains("sessions/"));
    }
}
