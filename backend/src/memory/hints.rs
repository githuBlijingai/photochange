//! 条件匹配与置信度：把库里的原始记录变成 agent 能用的 3 条提示。
//!
//! 两条铁律：
//! 1. n < 3 只展示不推荐（`advisory_only = true`），不许拿它当依据；
//! 2. 经验产生于旧模型/旧阈值时，同样降级为 advisory，并说明原因。

use serde::Serialize;
use serde_json::Value;

use crate::memory::store::Db;

/// 一次最多给 3 条：记忆一旦变成 token 洪水就会挤掉真正重要的上下文。
pub const MAX_HINTS: usize = 3;
/// 少于这个样本量只能参考，不能推荐。
pub const MIN_SAMPLE: u32 = 3;

#[derive(Debug, Clone)]
pub struct VersionCtx {
    pub model_set: String,
    pub qc_version: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hint {
    pub kind: String,
    pub text: String,
    pub source: String,
    pub n: u32,
    pub confidence: f64,
    /// 只展示、不推荐。agent 看到它就应当当作参考而不是依据。
    pub advisory_only: bool,
    pub reason: Option<String>,
    pub suggest: Option<Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HintsResponse {
    /// 有没有可用的提示。false 时理由是明确的，不能让 agent 误以为"没建议=用默认值"。
    pub available: bool,
    pub cold_start: bool,
    pub reason: Option<String>,
    pub fingerprint: Option<String>,
    pub hints: Vec<Hint>,
}

pub fn build(db: &Db, phash: Option<&str>, tags: &[String], ctx: &VersionCtx) -> HintsResponse {
    let query_tags = normalize(tags);
    let mut hints: Vec<Hint> = Vec::new();

    // 一、同图/同人命中：最直接的先验。
    if let Some(key) = phash {
        if let Some(fp) = db.fingerprints.get(key) {
            let small = fp.uses < MIN_SAMPLE;
            hints.push(Hint {
                kind: "fingerprint".to_string(),
                text: format!(
                    "这张图以前处理过 {} 次，上次结果是 {}",
                    fp.uses,
                    fp.last_outcome.as_deref().unwrap_or("未知")
                ),
                source: format!("fingerprints.json#{}", fp.key),
                n: fp.uses,
                confidence: (fp.uses as f64 / (fp.uses as f64 + 2.0)).min(1.0),
                advisory_only: small,
                reason: small.then(|| format!("只处理过 {} 次，仅作参考", fp.uses)),
                suggest: fp.last_params.clone(),
            });
        }
    }

    // 二、经验规则：按 tag 重合度排序，重合越多越可信。
    let mut scored: Vec<(usize, f64, &crate::memory::store::Rule)> = db
        .rules
        .iter()
        .filter_map(|rule| {
            let overlap = rule
                .tags
                .iter()
                .filter(|t| query_tags.contains(&t.to_ascii_lowercase()))
                .count();
            (overlap > 0).then(|| (overlap, rule.confidence(), rule))
        })
        .collect();
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    for (overlap, confidence, rule) in scored {
        if hints.len() >= MAX_HINTS {
            break;
        }
        let version_ok = rule.version_matches(&ctx.model_set, &ctx.qc_version);
        let sample_ok = rule.n >= MIN_SAMPLE;
        let advisory_only = !version_ok || !sample_ok;
        let reason = if !version_ok {
            Some(format!(
                "经验产生于旧版本（model_set={}, qc_version={}），当前是 {} / {}",
                rule.model_set, rule.qc_version, ctx.model_set, ctx.qc_version
            ))
        } else if !sample_ok {
            Some(format!("样本只有 {} 条，仅作参考", rule.n))
        } else {
            None
        };

        hints.push(Hint {
            kind: "experience".to_string(),
            text: format!(
                "命中 {} 条相关经验：{}（{}/{} 成功）",
                overlap,
                describe(&rule.action),
                rule.success,
                rule.n
            ),
            source: format!("experience.json#{}", rule.id),
            n: rule.n,
            confidence: round3(confidence),
            advisory_only,
            reason,
            suggest: Some(rule.action.clone()),
        });
    }

    let cold_start = db.rules.is_empty() && db.fingerprints.is_empty();
    let available = !hints.is_empty();
    let reason = if available {
        None
    } else if cold_start {
        Some("冷启动：记忆库还没有任何样本，按默认参数开始即可".to_string())
    } else {
        Some("没有匹配到这张图或这类条件的经验，按当前 QC 结果自行判断".to_string())
    };

    HintsResponse {
        available,
        cold_start,
        reason,
        fingerprint: phash.map(str::to_string),
        hints,
    }
}

fn describe(action: &Value) -> String {
    match action.get("op").and_then(Value::as_str) {
        Some(op) => {
            let params: Vec<String> = action
                .as_object()
                .map(|obj| {
                    obj.iter()
                        .filter(|(k, _)| k.as_str() != "op")
                        .map(|(k, v)| format!("{k}={v}"))
                        .collect()
                })
                .unwrap_or_default();
            if params.is_empty() {
                op.to_string()
            } else {
                format!("{op} {}", params.join(" "))
            }
        }
        None => action.to_string(),
    }
}

pub fn normalize(tags: &[String]) -> Vec<String> {
    let mut out: Vec<String> = tags
        .iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    out.sort();
    out.dedup();
    out
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::store::{Fingerprint, Rule};

    fn ctx() -> VersionCtx {
        VersionCtx {
            model_set: "m1".into(),
            qc_version: "q1".into(),
        }
    }

    fn rule(id: &str, tags: &[&str], n: u32, success: u32, model: &str) -> Rule {
        Rule {
            id: id.into(),
            tags: tags.iter().map(|t| t.to_string()).collect(),
            action: serde_json::json!({"op": "retouch", "degree": 0.5}),
            n,
            success,
            fail: n - success,
            model_set: model.into(),
            qc_version: "q1".into(),
            created_at: "t0".into(),
            updated_at: "t0".into(),
            note: None,
        }
    }

    #[test]
    fn cold_start_is_explicit() {
        let db = Db::default();
        let got = build(&db, None, &[], &ctx());
        assert!(!got.available);
        assert!(got.cold_start);
        assert!(got.reason.as_ref().unwrap().contains("冷启动"));
        assert!(got.hints.is_empty());
    }

    #[test]
    fn small_sample_is_advisory_only() {
        let mut db = Db::default();
        db.rules.push(rule("r1", &["oversmooth_fail"], 1, 1, "m1"));
        let got = build(&db, None, &["oversmooth_fail".into()], &ctx());
        assert!(got.available);
        assert_eq!(got.hints.len(), 1);
        assert!(got.hints[0].advisory_only);
        assert!(got.hints[0].reason.as_ref().unwrap().contains("1 条"));
    }

    #[test]
    fn enough_sample_is_recommended() {
        let mut db = Db::default();
        db.rules.push(rule("r1", &["oversmooth_fail"], 5, 4, "m1"));
        let got = build(&db, None, &["oversmooth_fail".into()], &ctx());
        assert!(!got.hints[0].advisory_only);
        assert!(got.hints[0].reason.is_none());
        assert!((got.hints[0].confidence - 5.0 / 7.0).abs() < 1e-3, "置信度是三位小数展示");
    }

    #[test]
    fn old_version_downgrades() {
        let mut db = Db::default();
        db.rules.push(rule("r1", &["oversmooth_fail"], 10, 9, "old_model"));
        let got = build(&db, None, &["oversmooth_fail".into()], &ctx());
        let hint = &got.hints[0];
        assert!(hint.advisory_only, "旧版本经验必须降级");
        assert!(hint.reason.as_deref().unwrap().contains("旧版本"));
    }

    #[test]
    fn no_overlap_no_hint() {
        let mut db = Db::default();
        db.rules.push(rule("r1", &["other_tag"], 10, 9, "m1"));
        let got = build(&db, None, &["oversmooth_fail".into()], &ctx());
        assert!(!got.available);
        assert!(got.reason.as_ref().unwrap().contains("没有匹配"));
    }

    #[test]
    fn at_most_three_hints() {
        let mut db = Db::default();
        for i in 0..6 {
            db.rules.push(rule(&format!("r{i}"), &["t"], 5, 5, "m1"));
        }
        let got = build(&db, None, &["t".into()], &ctx());
        assert_eq!(got.hints.len(), MAX_HINTS);
    }

    #[test]
    fn higher_overlap_ranks_first() {
        let mut db = Db::default();
        db.rules.push(rule("one", &["a"], 9, 9, "m1"));
        db.rules.push(rule("two", &["a", "b"], 3, 1, "m1"));
        let got = build(&db, None, &["a".into(), "b".into()], &ctx());
        assert_eq!(got.hints.len(), 2);
        assert!(got.hints[0].text.contains("2 条"), "重合 2 条应排第一");
    }

    #[test]
    fn fingerprint_hit_carries_last_params() {
        let mut db = Db::default();
        db.fingerprints.insert(
            "abc".into(),
            Fingerprint {
                key: "abc".into(),
                kind: "image".into(),
                width: 2048,
                height: 1365,
                first_seen: "t0".into(),
                last_seen: "t1".into(),
                uses: 5,
                last_params: Some(serde_json::json!({"op": "whiten", "strength": 0.4})),
                last_outcome: Some("pass".into()),
                last_qc: None,
            },
        );
        let got = build(&db, Some("abc"), &[], &ctx());
        assert!(got.available);
        assert_eq!(got.hints[0].kind, "fingerprint");
        assert!(!got.hints[0].advisory_only);
        assert_eq!(got.hints[0].suggest.as_ref().unwrap()["strength"], 0.4);
    }

    #[test]
    fn tags_normalized() {
        let got = normalize(&["A".into(), " a ".into(), "".into()]);
        assert_eq!(got, vec!["a".to_string()]);
    }
}
