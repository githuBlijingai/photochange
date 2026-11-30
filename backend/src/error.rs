//! 统一错误类型：所有对外错误都落到 `{"error":{"code","message","hint"}}`。

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;

pub type AppResult<T> = Result<T, AppError>;

#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("{message}")]
    BadRequest {
        message: String,
        hint: Option<String>,
    },

    #[error("{message}")]
    PathNotAllowed { message: String },

    #[error("{message}")]
    OpNotAllowed { message: String },

    #[error("{message}")]
    NotFound { message: String },

    #[error("{message}")]
    QuotaExceeded {
        message: String,
        hint: Option<String>,
    },

    #[error("{message}")]
    GateRejected {
        message: String,
        hint: Option<String>,
    },

    #[error("{message}")]
    RestoreDisabled { message: String },

    #[error("{message}")]
    Conflict { message: String },

    #[error("{message}")]
    Unavailable {
        message: String,
        hint: Option<String>,
    },

    #[error("{message}")]
    NotImplemented { message: String },

    /// worker 返回的业务错误：错误码原样透传给 agent。
    #[error("{message}")]
    Worker {
        code: String,
        message: String,
        hint: Option<String>,
    },

    #[error("文件读写失败：{0}")]
    Io(#[from] std::io::Error),

    #[error("序列化失败：{0}")]
    Json(#[from] serde_json::Error),
}

impl AppError {
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self::BadRequest {
            message: msg.into(),
            hint: None,
        }
    }

    pub fn bad_request_hint(msg: impl Into<String>, hint: impl Into<String>) -> Self {
        Self::BadRequest {
            message: msg.into(),
            hint: Some(hint.into()),
        }
    }

    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::NotFound {
            message: msg.into(),
        }
    }

    pub fn conflict(msg: impl Into<String>) -> Self {
        Self::Conflict {
            message: msg.into(),
        }
    }

    pub fn unimplemented(msg: impl Into<String>) -> Self {
        Self::NotImplemented {
            message: msg.into(),
        }
    }

    pub fn worker(
        code: impl Into<String>,
        message: impl Into<String>,
        hint: Option<String>,
    ) -> Self {
        Self::Worker {
            code: code.into(),
            message: message.into(),
            hint,
        }
    }

    /// 稳定错误码，客户端和 agent 都按它分支，不解析中文消息。
    pub fn code(&self) -> &str {
        match self {
            Self::BadRequest { .. } => "bad_request",
            Self::PathNotAllowed { .. } => "path_not_allowed",
            Self::OpNotAllowed { .. } => "op_not_allowed",
            Self::NotFound { .. } => "not_found",
            Self::QuotaExceeded { .. } => "quota_exceeded",
            Self::GateRejected { .. } => "gate_rejected",
            Self::RestoreDisabled { .. } => "restore_disabled",
            Self::Conflict { .. } => "conflict",
            Self::Unavailable { .. } => "unavailable",
            Self::NotImplemented { .. } => "not_implemented",
            Self::Worker { code, .. } => code,
            Self::Io(_) => "io_error",
            Self::Json(_) => "invalid_json",
        }
    }

    pub fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest { .. } | Self::OpNotAllowed { .. } => StatusCode::BAD_REQUEST,
            Self::PathNotAllowed { .. } | Self::RestoreDisabled { .. } => StatusCode::FORBIDDEN,
            Self::NotFound { .. } => StatusCode::NOT_FOUND,
            Self::Conflict { .. } => StatusCode::CONFLICT,
            Self::GateRejected { .. } => StatusCode::UNPROCESSABLE_ENTITY,
            Self::QuotaExceeded { .. } => StatusCode::TOO_MANY_REQUESTS,
            Self::Unavailable { .. } => StatusCode::SERVICE_UNAVAILABLE,
            Self::NotImplemented { .. } => StatusCode::NOT_IMPLEMENTED,
            Self::Worker { code, .. } => worker_status(code),
            Self::Io(_) | Self::Json(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    fn parts(&self) -> (String, Option<String>) {
        let hint = match self {
            Self::BadRequest { hint, .. }
            | Self::QuotaExceeded { hint, .. }
            | Self::GateRejected { hint, .. }
            | Self::Unavailable { hint, .. } => hint.clone(),
            Self::Worker { hint, .. } => hint.clone(),
            _ => None,
        };
        (self.to_string(), hint)
    }
}

/// worker 的错误码决定 HTTP 状态：能看懂的上游调用方才能正确重试。
fn worker_status(code: &str) -> StatusCode {
    match code {
        "bad_request" | "unknown_model" | "invalid_params" => StatusCode::BAD_REQUEST,
        "no_face" | "no_skin" | "no_teeth" | "no_sclera" | "no_lips" | "empty_region"
        | "landmark_failed" | "gate_failed" | "gate_rejected" | "identity_unavailable"
        | "identity_drift" => StatusCode::UNPROCESSABLE_ENTITY,
        "not_implemented" => StatusCode::NOT_IMPLEMENTED,
        "qc_failed" => StatusCode::CONFLICT,
        "identity_failed" => StatusCode::UNPROCESSABLE_ENTITY,
        "not_initialized" | "worker_closed" | "worker_timeout" | "budget_exhausted"
        | "resident_limit" | "load_failed" | "pool_reentry" | "model_unavailable" => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let status = self.status();
        let code = self.code();
        let (message, hint) = self.parts();
        let body = serde_json::json!({
            "error": {
                "code": code,
                "message": message,
                "hint": hint,
            }
        });
        (status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes_are_stable() {
        assert_eq!(AppError::bad_request("x").code(), "bad_request");
        assert_eq!(
            AppError::PathNotAllowed {
                message: "x".into()
            }
            .code(),
            "path_not_allowed"
        );
        assert_eq!(
            AppError::RestoreDisabled {
                message: "x".into()
            }
            .code(),
            "restore_disabled"
        );
    }

    #[test]
    fn status_mapping_matches_contract() {
        // 部件区域找不到（闭嘴/闭眼）是可理解的输入问题，不是服务器错误。
        for code in ["no_teeth", "no_sclera", "no_lips", "no_skin", "landmark_failed", "empty_region"] {
            assert_eq!(
                AppError::worker(code, "x", None).status(),
                StatusCode::UNPROCESSABLE_ENTITY,
                "{code}"
            );
        }
        assert_eq!(
            AppError::worker("model_unavailable", "x", None).status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            AppError::PathNotAllowed {
                message: "x".into()
            }
            .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            AppError::QuotaExceeded {
                message: "x".into(),
                hint: None
            }
            .status(),
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(
            AppError::GateRejected {
                message: "x".into(),
                hint: None
            }
            .status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
    }
}
