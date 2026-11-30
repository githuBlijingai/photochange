//! 记忆库的落盘层。
//!
//! 三个文件，职责分开：
//! - `fingerprints.json`：图/人指纹索引，只有哈希与统计；
//! - `experience.json`：条件→动作→结果的结构化经验；
//! - `tasks.jsonl`：逐行追加的任务记录，可 grep、可导。
//!
//! 所有写入都是"先写 tmp 再 rename"；读到坏文件只告警不阻断启动。

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{AppError, AppResult};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fingerprint {
    pub key: String,
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    pub first_seen: String,
    pub last_seen: String,
    #[serde(default)]
    pub uses: u32,
    #[serde(default)]
    pub last_params: Option<Value>,
    #[serde(default)]
    pub last_outcome: Option<String>,
    #[serde(default)]
    pub last_qc: Option<Value>,
}

fn default_kind() -> String {
    "image".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rule {
    pub id: String,
    pub tags: Vec<String>,
    pub action: Value,
    #[serde(default)]
    pub n: u32,
    #[serde(default)]
    pub success: u32,
    #[serde(default)]
    pub fail: u32,
    #[serde(default)]
    pub model_set: String,
    #[serde(default)]
    pub qc_version: String,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub note: Option<String>,
}

impl Rule {
    /// 拉普拉斯平滑：n=0 给 0.5，避免小样本被吹成 100%。
    pub fn confidence(&self) -> f64 {
        (self.success as f64 + 1.0) / (self.n as f64 + 2.0)
    }

    pub fn version_matches(&self, model_set: &str, qc_version: &str) -> bool {
        self.model_set == model_set && self.qc_version == qc_version
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Db {
    #[serde(default)]
    pub fingerprints: BTreeMap<String, Fingerprint>,
    #[serde(default)]
    pub rules: Vec<Rule>,
    /// 一共给出过多少次提示、其中多少次真的有命中，用来观察记忆是否在起作用。
    #[serde(default)]
    pub hints_served: u64,
    #[serde(default)]
    pub hints_hit: u64,
}

pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    pub fn ensure(&self) -> AppResult<()> {
        fs::create_dir_all(&self.root)?;
        Ok(())
    }

    pub fn load(&self) -> Db {
        let mut db = Db::default();

        match fs::read(self.path("fingerprints.json")) {
            Ok(bytes) => match serde_json::from_slice::<BTreeMap<String, Fingerprint>>(&bytes) {
                Ok(map) => db.fingerprints = map,
                Err(err) => tracing::warn!(error = %err, "fingerprints.json 损坏，按空库处理"),
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => tracing::warn!(error = %err, "读取 fingerprints.json 失败"),
        }

        match fs::read(self.path("experience.json")) {
            Ok(bytes) => match serde_json::from_slice::<ExampleFile>(&bytes) {
                Ok(file) => {
                    db.rules = file.rules;
                    db.hints_served = file.hints_served;
                    db.hints_hit = file.hints_hit;
                }
                Err(err) => tracing::warn!(error = %err, "experience.json 损坏，按空库处理"),
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => tracing::warn!(error = %err, "读取 experience.json 失败"),
        }

        db
    }

    pub fn save(&self, db: &Db) -> AppResult<()> {
        self.ensure()?;

        let fingerprints = serde_json::to_vec_pretty(&db.fingerprints)?;
        atomic_write(&self.path("fingerprints.json"), &fingerprints)?;

        let experience = ExampleFile {
            rules: db.rules.clone(),
            hints_served: db.hints_served,
            hints_hit: db.hints_hit,
        };
        let bytes = serde_json::to_vec_pretty(&experience)?;
        atomic_write(&self.path("experience.json"), &bytes)?;
        Ok(())
    }

    pub fn append_task(&self, record: &Value) -> AppResult<()> {
        self.ensure()?;
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.path("tasks.jsonl"))?;
        let line = serde_json::to_string(record)?;
        file.write_all(line.as_bytes())?;
        file.write_all(b"\n")?;
        file.flush()?;
        Ok(())
    }

    pub fn task_count(&self) -> usize {
        fs::read_to_string(self.path("tasks.jsonl"))
            .map(|raw| raw.lines().filter(|l| !l.trim().is_empty()).count())
            .unwrap_or(0)
    }

    pub fn fingerprint_bytes(&self) -> u64 {
        fs::metadata(self.path("fingerprints.json"))
            .map(|m| m.len())
            .unwrap_or(0)
    }
}

/// `experience.json` 的外层结构：规则数组 + 两个命中计数。
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ExampleFile {
    #[serde(default)]
    rules: Vec<Rule>,
    #[serde(default)]
    hints_served: u64,
    #[serde(default)]
    hints_hit: u64,
}

fn atomic_write(path: &Path, bytes: &[u8]) -> AppResult<()> {
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path).map_err(|err| {
        AppError::Io(std::io::Error::new(
            err.kind(),
            format!("写入 {} 失败：{err}", path.display()),
        ))
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_store_loads_empty_db() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path());
        let db = store.load();
        assert!(db.fingerprints.is_empty());
        assert!(db.rules.is_empty());
        assert_eq!(store.task_count(), 0);
    }

    #[test]
    fn save_then_load_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path());
        let mut db = Db::default();
        db.rules.push(Rule {
            id: "r1".into(),
            tags: vec!["a".into()],
            action: serde_json::json!({"op": "retouch"}),
            n: 4,
            success: 3,
            fail: 1,
            model_set: "m1".into(),
            qc_version: "q1".into(),
            created_at: "t0".into(),
            updated_at: "t1".into(),
            note: None,
        });
        store.save(&db).unwrap();
        let loaded = store.load();
        assert_eq!(loaded.rules.len(), 1);
        assert_eq!(loaded.rules[0].confidence(), 4.0 / 6.0);
    }

    #[test]
    fn corrupt_files_do_not_break_load() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path());
        fs::write(store.path("fingerprints.json"), b"{ not json").unwrap();
        fs::write(store.path("experience.json"), b"[[[").unwrap();
        let db = store.load();
        assert!(db.rules.is_empty());
    }

    #[test]
    fn tasks_append_line_by_line() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path());
        store.append_task(&serde_json::json!({"a": 1})).unwrap();
        store.append_task(&serde_json::json!({"b": 2})).unwrap();
        assert_eq!(store.task_count(), 2);
        let raw = fs::read_to_string(store.path("tasks.jsonl")).unwrap();
        assert!(raw.ends_with('\n'));
        assert_eq!(raw.lines().count(), 2);
    }
}
