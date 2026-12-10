use crate::config::Config;
use std::{sync::Arc, time::Duration};

#[derive(Clone)]
pub struct AppState {
    pub cfg: Arc<Config>,
    /// Client for the local inference sidecar.
    pub http: reqwest::Client,
}

impl AppState {
    pub fn new(cfg: Config) -> Self {
        let http = reqwest::Client::builder()
            .no_proxy() // the sidecar is local; a system proxy must not intercept it
            .connect_timeout(Duration::from_secs(1))
            .build()
            .unwrap_or_default();
        Self {
            cfg: Arc::new(cfg),
            http,
        }
    }
}
