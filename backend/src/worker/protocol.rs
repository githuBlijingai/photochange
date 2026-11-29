//! worker 子进程的线协议。
//!
//! 一行一个 JSON，UTF-8。三种行：请求（我们发）、响应、进度事件。其余一律视为
//! 脏输出：记录但不崩，因为 stdout 被第三方库污染是常态。

use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Serialize)]
pub struct RequestLine<'a> {
    pub id: &'a str,
    pub method: &'a str,
    pub params: &'a Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ErrorPayload {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub hint: Option<String>,
}

#[derive(Debug)]
pub enum Incoming {
    Response {
        id: String,
        ok: bool,
        result: Option<Value>,
        error: Option<ErrorPayload>,
    },
    Progress {
        id: Option<String>,
        stage: String,
        pct: f64,
        detail: Option<String>,
    },
    /// 不是协议行（第三方 print、半行、乱码）。
    Malformed,
}

pub fn parse_line(line: &str) -> Incoming {
    let Ok(value) = serde_json::from_str::<Value>(line) else {
        return Incoming::Malformed;
    };
    let Some(obj) = value.as_object() else {
        return Incoming::Malformed;
    };

    if let Some(event) = obj.get("event").and_then(Value::as_str) {
        if event == "progress" {
            return Incoming::Progress {
                id: obj.get("id").and_then(Value::as_str).map(str::to_string),
                stage: obj
                    .get("stage")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string(),
                pct: obj.get("pct").and_then(Value::as_f64).unwrap_or(0.0),
                detail: obj.get("detail").and_then(Value::as_str).map(str::to_string),
            };
        }
        return Incoming::Malformed;
    }

    let Some(id) = obj.get("id").and_then(Value::as_str) else {
        return Incoming::Malformed;
    };
    let Some(ok) = obj.get("ok").and_then(Value::as_bool) else {
        return Incoming::Malformed;
    };
    let error = obj
        .get("error")
        .and_then(|e| serde_json::from_value::<ErrorPayload>(e.clone()).ok())
        .filter(|_| !ok);

    Incoming::Response {
        id: id.to_string(),
        ok,
        result: obj.get("result").cloned(),
        error,
    }
}

/// 按方法配超时：大活给 1 小时，其余 10 分钟。
pub fn timeout_for(method: &str) -> Duration {
    match method {
        "init" | "upscale" | "oneclick" => Duration::from_secs(3600),
        _ => Duration::from_secs(600),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ok_response() {
        let got = parse_line(r#"{"id":"a1","ok":true,"result":{"width":2048}}"#);
        match got {
            Incoming::Response { id, ok, result, .. } => {
                assert_eq!(id, "a1");
                assert!(ok);
                assert_eq!(result.unwrap()["width"], 2048);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn parses_error_response() {
        let got = parse_line(
            r#"{"id":"b2","ok":false,"error":{"code":"no_face","message":"未检测到人脸","hint":"换一张"}}"#,
        );
        match got {
            Incoming::Response { ok, error, .. } => {
                assert!(!ok);
                let err = error.unwrap();
                assert_eq!(err.code, "no_face");
                assert_eq!(err.hint.as_deref(), Some("换一张"));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn parses_progress() {
        let got = parse_line(r#"{"event":"progress","id":"c3","stage":"sr","pct":0.42,"detail":"tile 21/48"}"#);
        match got {
            Incoming::Progress { stage, pct, .. } => {
                assert_eq!(stage, "sr");
                assert!((pct - 0.42).abs() < 1e-9);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn dirty_lines_are_malformed_not_fatal() {
        assert!(matches!(parse_line("这不是 JSON"), Incoming::Malformed));
        assert!(matches!(parse_line(""), Incoming::Malformed));
        assert!(matches!(parse_line(r#"{"hello":1}"#), Incoming::Malformed));
        assert!(matches!(parse_line("[1,2,3]"), Incoming::Malformed));
        assert!(matches!(
            parse_line(r#"{"event":"unknown","id":"x"}"#),
            Incoming::Malformed
        ));
    }

    #[test]
    fn timeouts_follow_contract() {
        assert_eq!(timeout_for("init").as_secs(), 3600);
        assert_eq!(timeout_for("upscale").as_secs(), 3600);
        assert_eq!(timeout_for("oneclick").as_secs(), 3600);
        assert_eq!(timeout_for("retouch").as_secs(), 600);
        assert_eq!(timeout_for("qc").as_secs(), 600);
    }
}
