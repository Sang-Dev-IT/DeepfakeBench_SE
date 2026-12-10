use crate::state::AppState;
use axum::{
    extract::{DefaultBodyLimit, State},
    http::{header, HeaderValue},
    middleware,
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use tower_http::{services::ServeDir, set_header::SetResponseHeader, trace::TraceLayer};

pub mod infer;
pub mod runs;
pub mod samples;
pub mod stream;

pub fn router(state: AppState) -> Router {
    let web_dir = state.cfg.web_dir.clone();
    Router::new()
        .route("/api/health", get(health))
        .route("/api/runs", get(runs::list))
        .route("/api/runs/:id/metrics", get(runs::metrics))
        .route("/api/runs/:id/results", get(runs::results))
        .route("/api/runs/:id/probes", get(runs::probes))
        .route("/api/runs/:id/stream", get(stream::stream))
        .route("/api/runs/:id/samples/:dataset", get(samples::list))
        .route(
            "/api/runs/:id/samples/:dataset/image/:sample_id",
            get(samples::image),
        )
        .route("/api/results/compare", get(runs::compare))
        .route(
            "/api/infer",
            post(infer::infer).layer(DefaultBodyLimit::max(infer::MAX_BODY_BYTES)),
        )
        // no-cache still allows 304s, but a browser never shows a stale UI after an update.
        .fallback_service(SetResponseHeader::if_not_present(
            ServeDir::new(web_dir),
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        ))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            crate::guard::local_only,
        ))
        .with_state(state)
        .layer(TraceLayer::new_for_http())
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    let runs = crate::runs::discover(&state.cfg.runs_dir).len();
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "runs": runs,
        "sidecar": infer::sidecar_status(&state).await,
    }))
}
