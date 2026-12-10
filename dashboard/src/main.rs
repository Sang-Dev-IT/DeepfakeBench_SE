use clap::Parser;
use deepfake_dashboard::{config::Config, routes, sidecar, state::AppState};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cfg = Config::parse();
    // A (host, port) pair also handles IPv6 literals such as ::1.
    let (host, port) = (cfg.bind.clone(), cfg.port);
    let state = AppState::new(cfg);
    let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
    // Held until main returns: dropping it stops the sidecar this dashboard started.
    let _sidecar = sidecar::ensure_running(&state.cfg, &state.http).await;
    let app = routes::router(state);

    tracing::info!("dashboard listening on http://{}", listener.local_addr()?);

    // No graceful shutdown on purpose: open SSE streams would keep it waiting forever.
    tokio::select! {
        served = axum::serve(listener, app) => served?,
        _ = tokio::signal::ctrl_c() => tracing::info!("shutting down"),
    }
    Ok(())
}
