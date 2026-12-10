//! Image samples (most confident / most confidently wrong predictions) per dataset.
//!
//! The trainer-written samples file holds filesystem paths. Those never reach the
//! browser: clients only see an opaque sample id and fetch the image through
//! `image`, which re-resolves the path and refuses anything outside the allowed roots.

use crate::error::AppError;
use crate::runs::{self, RunDir};
use crate::state::AppState;
use axum::{
    body::Body,
    extract::{Path, State},
    http::{header, HeaderValue, Response, StatusCode},
    Json,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

const MAX_IMAGE_BYTES: u64 = 10 * 1024 * 1024;

#[derive(Debug, Deserialize)]
struct SamplesFile {
    #[serde(default)]
    dataset: String,
    #[serde(default)]
    step: u64,
    #[serde(default)]
    samples: Vec<Sample>,
}

#[derive(Debug, Deserialize)]
struct Sample {
    id: String,
    path: String,
    label: u8,
    prob: f64,
    correct: bool,
}

#[derive(Debug, Serialize)]
pub struct SampleOut {
    id: String,
    label: u8,
    prob: f64,
    correct: bool,
    /// `None` when the recorded file is missing or outside the allowed roots.
    image_url: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SamplesResponse {
    run_id: String,
    dataset: String,
    step: u64,
    samples: Vec<SampleOut>,
}

/// Mirrors `_safe_name` in `training/dashboard_sink.py`.
pub fn safe_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

async fn load_samples(run: &RunDir, dataset: &str) -> Result<SamplesFile, AppError> {
    let path = run
        .path
        .join(format!("samples_{}.json", safe_name(dataset)));
    let bytes = tokio::fs::read(&path)
        .await
        .map_err(|_| AppError::NotFound(format!("no samples for dataset '{dataset}'")))?;
    serde_json::from_slice(&bytes).map_err(|e| AppError::Internal(format!("bad samples file: {e}")))
}

/// The run directory only: image requests must not re-read the whole metrics log.
fn find_run(state: &AppState, id: &str) -> Result<RunDir, AppError> {
    runs::find(&state.cfg.runs_dir, id)
        .ok_or_else(|| AppError::NotFound(format!("run '{id}' not found")))
}

fn encode_segment(segment: &str) -> String {
    segment
        .bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
                char::from(b).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

/// UNC and device paths (`\\host\share`, `\\.\pipe`). Merely resolving one makes Windows
/// connect out (and offer credentials), so they are refused before any filesystem call.
fn is_network_or_device_path(path: &str) -> bool {
    let is_sep = |b: &u8| matches!(b, b'\\' | b'/');
    matches!(path.as_bytes(), [a, b, ..] if is_sep(a) && is_sep(b))
}

pub async fn list(
    State(state): State<AppState>,
    Path((id, dataset)): Path<(String, String)>,
) -> Result<Json<SamplesResponse>, AppError> {
    let run = find_run(&state, &id)?;
    let file = load_samples(&run, &dataset).await?;
    let safe = safe_name(&dataset);
    let mut samples = Vec::with_capacity(file.samples.len());
    for s in file.samples {
        let servable = resolve_image(&s.path, &run, &state.cfg.data_roots)
            .await
            .is_some();
        samples.push(SampleOut {
            image_url: servable.then(|| {
                format!(
                    "/api/runs/{}/samples/{}/image/{}",
                    encode_segment(&run.id),
                    safe,
                    encode_segment(&s.id)
                )
            }),
            id: s.id,
            label: s.label,
            prob: s.prob,
            correct: s.correct,
        });
    }
    Ok(Json(SamplesResponse {
        run_id: run.id,
        dataset: file.dataset,
        step: file.step,
        samples,
    }))
}

pub(crate) fn content_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("image/png")
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn has_image_extension(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            matches!(
                e.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp"
            )
        })
        .unwrap_or(false)
}

/// Resolve a trainer-recorded path to a real file under one of the allowed roots.
async fn resolve_image(recorded: &str, run: &RunDir, extra_roots: &[PathBuf]) -> Option<PathBuf> {
    if is_network_or_device_path(recorded) {
        return None;
    }
    let mut roots = vec![run.path.clone(), PathBuf::from(".")];
    roots.extend(extra_roots.iter().cloned());
    let mut canonical_roots = Vec::new();
    for root in &roots {
        if let Ok(c) = tokio::fs::canonicalize(root).await {
            canonical_roots.push(c);
        }
    }
    let recorded = std::path::Path::new(recorded);
    let candidates: Vec<PathBuf> = if recorded.is_absolute() {
        vec![recorded.to_path_buf()]
    } else {
        roots.iter().map(|r| r.join(recorded)).collect()
    };
    for candidate in candidates {
        let Ok(real) = tokio::fs::canonicalize(&candidate).await else {
            continue;
        };
        if has_image_extension(&real) && canonical_roots.iter().any(|root| real.starts_with(root)) {
            return Some(real);
        }
    }
    None
}

pub async fn image(
    State(state): State<AppState>,
    Path((id, dataset, sample_id)): Path<(String, String, String)>,
) -> Result<Response<Body>, AppError> {
    let run = find_run(&state, &id)?;
    let file = load_samples(&run, &dataset).await?;
    let not_found = || AppError::NotFound("image not available".into());
    let sample = file
        .samples
        .iter()
        .find(|s| s.id == sample_id)
        .ok_or_else(not_found)?;
    let real = resolve_image(&sample.path, &run, &state.cfg.data_roots)
        .await
        .ok_or_else(not_found)?;

    let meta = tokio::fs::metadata(&real).await.map_err(|_| not_found())?;
    if meta.len() > MAX_IMAGE_BYTES {
        return Err(not_found());
    }
    let bytes = tokio::fs::read(&real).await.map_err(|_| not_found())?;
    let ctype = content_type(&bytes).ok_or_else(not_found)?;

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, HeaderValue::from_static(ctype))
        .header(
            header::X_CONTENT_TYPE_OPTIONS,
            HeaderValue::from_static("nosniff"),
        )
        .header(
            header::CACHE_CONTROL,
            HeaderValue::from_static("public, max-age=3600"),
        )
        .body(Body::from(bytes))
        .map_err(|e| AppError::Internal(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_name_matches_the_python_sink() {
        assert_eq!(safe_name("Real/Fake 140k"), "Real_Fake_140k");
        assert_eq!(safe_name("Celeb-DF-v2"), "Celeb-DF-v2");
        assert_eq!(safe_name("../x"), ".._x");
    }

    #[test]
    fn network_and_device_paths_are_refused_before_touching_them() {
        for bad in [
            r"\\attacker\share\a.png",
            "//attacker/share/a.png",
            r"\\.\pipe\x.png",
            r"\/attacker\a.png",
            r"\\?\UNC\attacker\a.png",
        ] {
            assert!(is_network_or_device_path(bad), "{bad}");
        }
        for ok in [
            r"C:\data\a.png",
            "RealFake140k/real/a.png",
            "/srv/a.png",
            "",
        ] {
            assert!(!is_network_or_device_path(ok), "{ok}");
        }
    }

    #[test]
    fn url_segments_are_percent_encoded() {
        assert_eq!(encode_segment("run_lr#2 50%"), "run_lr%232%2050%25");
        assert_eq!(encode_segment("D-1.x_~"), "D-1.x_~");
        assert_eq!(encode_segment("a/b?c"), "a%2Fb%3Fc");
    }

    #[test]
    fn content_type_sniffs_magic_bytes() {
        assert_eq!(content_type(&[0xFF, 0xD8, 0xFF, 0xE0]), Some("image/jpeg"));
        assert_eq!(content_type(b"\x89PNG\r\n\x1a\n...."), Some("image/png"));
        assert_eq!(content_type(b"RIFF\0\0\0\0WEBPVP8 "), Some("image/webp"));
        assert_eq!(content_type(b"<svg onload=alert(1)>"), None);
        assert_eq!(content_type(b""), None);
    }
}
