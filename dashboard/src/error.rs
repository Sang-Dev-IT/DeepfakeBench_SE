use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;

#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    BadRequest(String),
    /// Any other client-visible refusal.
    #[error("{1}")]
    Rejected(StatusCode, String),
    /// The Python inference server is not reachable.
    #[error("inference server is not running")]
    SidecarDown,
    /// Detail is logged, never sent to the client.
    #[error("internal error")]
    Internal(String),
}

impl From<std::io::Error> for AppError {
    fn from(err: std::io::Error) -> Self {
        AppError::Internal(err.to_string())
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        if matches!(self, AppError::SidecarDown) {
            let body = json!({ "error": self.to_string(), "sidecar": "down" });
            return (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
        }
        let (status, message) = match &self {
            AppError::Rejected(status, msg) => (*status, msg.clone()),
            AppError::SidecarDown => (StatusCode::SERVICE_UNAVAILABLE, self.to_string()),
            AppError::NotFound(msg) => (StatusCode::NOT_FOUND, msg.clone()),
            AppError::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg.clone()),
            AppError::Internal(detail) => {
                tracing::error!(%detail, "internal error");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal error".to_string(),
                )
            }
        };
        (status, Json(json!({ "error": message }))).into_response()
    }
}
