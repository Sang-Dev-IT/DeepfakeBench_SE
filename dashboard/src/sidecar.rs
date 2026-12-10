//! Starts the Python inference sidecar together with the dashboard.

use crate::config::Config;
use reqwest::Url;
use std::{process::Stdio, time::Duration};
use tokio::process::{Child, Command};

/// The sidecar script, relative to the repo root the dashboard runs from.
pub const SCRIPT: &str = "dashboard/sidecar/server.py";

/// Port to start the sidecar on, or None when the URL does not point at this machine
/// (a remote sidecar is somebody else's to start).
pub fn local_port(sidecar_url: &str) -> Option<u16> {
    let url = Url::parse(sidecar_url).ok()?;
    match url.host_str()? {
        "127.0.0.1" | "localhost" | "[::1]" | "::1" => url.port_or_known_default(),
        _ => None,
    }
}

/// Spawns the sidecar unless it already answers or `--no-sidecar` was given.
/// The returned child is killed when it is dropped, i.e. when the dashboard exits.
pub async fn ensure_running(cfg: &Config, http: &reqwest::Client) -> Option<Child> {
    if cfg.no_sidecar {
        return None;
    }
    let health = format!("{}/healthz", cfg.sidecar_url.trim_end_matches('/'));
    let up = http
        .get(&health)
        .timeout(Duration::from_secs(2))
        .send()
        .await
        .is_ok_and(|res| res.status().is_success());
    if up {
        tracing::info!("sidecar already running at {}", cfg.sidecar_url);
        return None;
    }
    let Some(port) = local_port(&cfg.sidecar_url) else {
        tracing::warn!("sidecar {} is not local, not starting it", cfg.sidecar_url);
        return None;
    };
    let mut cmd = Command::new(&cfg.python);
    cmd.arg(SCRIPT)
        .args(["--port", &port.to_string()])
        .stdin(Stdio::null())
        .kill_on_drop(true);
    match cmd.spawn() {
        Ok(child) => {
            tracing::info!(
                "started sidecar (pid {:?}): {} {SCRIPT} --port {port}",
                child.id(),
                cfg.python.display()
            );
            Some(child)
        }
        Err(err) => {
            tracing::warn!(
                "could not start the sidecar with {}: {err}; the Demo page stays off",
                cfg.python.display()
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_loopback_sidecar_is_started() {
        assert_eq!(local_port("http://127.0.0.1:8765"), Some(8765));
        assert_eq!(local_port("http://localhost:9000/"), Some(9000));
        assert_eq!(local_port("http://127.0.0.1"), Some(80));
        assert_eq!(local_port("http://10.0.0.5:8765"), None);
        assert_eq!(local_port("not a url"), None);
    }
}
