//! Live inference: validate an uploaded image and hand it to the Python sidecar.
//! When the sidecar is not running the answer is an explicit 503, never a made-up score.

use crate::error::AppError;
use crate::routes::samples::content_type;
use crate::state::AppState;
use axum::{
    extract::{multipart::MultipartError, Multipart, State},
    http::{header, StatusCode},
    Json,
};
use serde_json::{json, Value};
use std::time::Duration;

const MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024;
/// Request body limit: the image plus multipart framing.
pub const MAX_BODY_BYTES: usize = MAX_IMAGE_BYTES + 64 * 1024;
/// Generous: the first forward pass on CPU is slow.
const INFER_TIMEOUT: Duration = Duration::from_secs(60);
const PROBE_TIMEOUT: Duration = Duration::from_millis(800);

fn rejected(err: MultipartError) -> AppError {
    AppError::Rejected(err.status(), err.body_text())
}

fn valid_model(name: &str) -> bool {
    (1..=32).contains(&name.len())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn sidecar_url(state: &AppState, path: &str) -> String {
    format!("{}{path}", state.cfg.sidecar_url.trim_end_matches('/'))
}

pub async fn infer(
    State(state): State<AppState>,
    mut form: Multipart,
) -> Result<Json<Value>, AppError> {
    let mut image = None;
    let mut model = String::from("xception");
    while let Some(field) = form.next_field().await.map_err(rejected)? {
        match field.name() {
            Some("file") => image = Some(field.bytes().await.map_err(rejected)?),
            Some("model") => model = field.text().await.map_err(rejected)?,
            _ => {}
        }
    }
    let image = image.ok_or_else(|| AppError::BadRequest("missing 'file' field".into()))?;
    if !valid_model(&model) {
        return Err(AppError::BadRequest("invalid model name".into()));
    }
    if image.len() > MAX_IMAGE_BYTES {
        return Err(AppError::Rejected(
            StatusCode::PAYLOAD_TOO_LARGE,
            "image is larger than 5 MB".into(),
        ));
    }
    let kind = content_type(&image).ok_or_else(|| {
        AppError::Rejected(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "only JPEG, PNG or WebP images".into(),
        )
    })?;

    let response = state
        .http
        .post(sidecar_url(&state, "/infer"))
        .query(&[("model", model.as_str())])
        .header(header::CONTENT_TYPE, kind)
        .timeout(INFER_TIMEOUT)
        .body(image)
        .send()
        .await
        .map_err(|err| {
            tracing::warn!(%err, "sidecar request failed");
            if err.is_timeout() && !err.is_connect() {
                // It is running, just slow (CPU, or a GPU busy training).
                AppError::Rejected(
                    StatusCode::GATEWAY_TIMEOUT,
                    "the model took too long to answer".into(),
                )
            } else {
                AppError::SidecarDown
            }
        })?;

    let status = response.status();
    let mut body: Value = response.json().await.map_err(|_| {
        AppError::Rejected(
            StatusCode::BAD_GATEWAY,
            "invalid response from the inference server".into(),
        )
    })?;
    if !status.is_success() {
        let message = body["error"]
            .as_str()
            .unwrap_or("inference failed")
            .to_string();
        let code = match status.as_u16() {
            400 => StatusCode::BAD_REQUEST,
            404 => StatusCode::NOT_FOUND,
            413 => StatusCode::PAYLOAD_TOO_LARGE,
            _ => StatusCode::BAD_GATEWAY,
        };
        return Err(AppError::Rejected(code, message));
    }
    if let Some(map) = body.as_object_mut() {
        map.insert("source".into(), json!("live"));
    }
    Ok(Json(body))
}

/// `{"up": true, "device", "models"}` or `{"up": false}`.
pub async fn sidecar_status(state: &AppState) -> Value {
    let probe = state
        .http
        .get(sidecar_url(state, "/models"))
        .timeout(PROBE_TIMEOUT)
        .send()
        .await;
    if let Ok(response) = probe {
        if response.status().is_success() {
            if let Ok(mut body) = response.json::<Value>().await {
                if let Some(map) = body.as_object_mut() {
                    map.insert("up".into(), json!(true));
                    return body;
                }
            }
        }
    }
    json!({ "up": false })
}
