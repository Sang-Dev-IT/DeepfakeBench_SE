//! DeepfakeBench dashboard: serves training progress (live or replayed) and
//! evaluation results written by `training/dashboard_sink.py`.

pub mod config;
pub mod error;
pub mod guard;
pub mod model;
pub mod replay;
pub mod routes;
pub mod runs;
pub mod sidecar;
pub mod state;
pub mod tail;
