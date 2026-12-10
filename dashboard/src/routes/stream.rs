//! `GET /api/runs/:id/stream` as Server-Sent Events.
//!
//! * `mode=live` (default): backlog first, then new lines as the trainer writes them.
//!   The stream ends after a `run_end` event.
//! * `mode=replay`: the recorded run played back with its own pacing divided by `speed`,
//!   closed by a `replay_end` event.
//!
//! `from_step` skips train/test events before that step; `run_start` and `run_end`
//! are always delivered. Pausing or seeking is a reconnect with a new `from_step`.

use crate::error::AppError;
use crate::model::LogEvent;
use crate::replay;
use crate::runs::{self, LogLine};
use crate::state::AppState;
use crate::tail::Tailer;
use axum::{
    extract::{Path, Query, State},
    response::sse::{Event as SseEvent, KeepAlive, Sse},
};
use futures_util::Stream;
use serde::Deserialize;
use std::convert::Infallible;
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::{wrappers::ReceiverStream, StreamExt};

const POLL_INTERVAL: Duration = Duration::from_millis(250);
const KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(15);

#[derive(Debug, Deserialize, Default, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Mode {
    #[default]
    Live,
    Replay,
}

#[derive(Debug, Deserialize)]
pub struct StreamQuery {
    #[serde(default)]
    mode: Mode,
    speed: Option<f64>,
    #[serde(default)]
    from_step: u64,
}

fn wanted(event: &LogEvent, from_step: u64) -> bool {
    match event {
        LogEvent::Train(t) => t.step >= from_step,
        LogEvent::Test(t) => t.step >= from_step,
        LogEvent::Probe(_) | LogEvent::Unknown => false,
        LogEvent::RunStart(_) | LogEvent::RunEnd(_) => true,
    }
}

fn to_sse(line: &LogLine) -> Option<SseEvent> {
    Some(
        SseEvent::default()
            .event(line.event.name()?)
            // a bare CR is legal JSON whitespace but axum panics on it in SSE data
            .data(line.raw.replace('\r', " ")),
    )
}

pub async fn stream(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(query): Query<StreamQuery>,
) -> Result<Sse<impl Stream<Item = Result<SseEvent, Infallible>>>, AppError> {
    let run = runs::find(&state.cfg.runs_dir, &id)
        .ok_or_else(|| AppError::NotFound(format!("run '{id}' not found")))?;
    let speed = query.speed.unwrap_or(1.0);
    if !speed.is_finite() {
        return Err(AppError::BadRequest("speed must be a finite number".into()));
    }

    let (tx, rx) = mpsc::channel::<SseEvent>(256);
    let path = run.metrics_path();
    match query.mode {
        Mode::Live => {
            tokio::spawn(live_task(path, query.from_step, tx));
        }
        Mode::Replay => {
            tokio::spawn(replay_task(
                path,
                query.from_step,
                replay::clamp_speed(speed),
                tx,
            ));
        }
    }

    let events = ReceiverStream::new(rx).map(Ok::<_, Infallible>);
    Ok(Sse::new(events).keep_alive(KeepAlive::new().interval(KEEP_ALIVE_INTERVAL)))
}

/// Ends when the client disconnects (a failed send) or after run_end.
async fn live_task(path: PathBuf, from_step: u64, tx: mpsc::Sender<SseEvent>) {
    let mut tailer = Tailer::new(path);
    loop {
        // A missing file just means the trainer has not created it yet: keep polling.
        if let Ok(lines) = tailer.poll().await {
            let parsed = runs::parse_lines(lines);
            let count = parsed.len();
            for (index, line) in parsed.into_iter().enumerate() {
                if !wanted(&line.event, from_step) {
                    continue;
                }
                let Some(event) = to_sse(&line) else { continue };
                if tx.send(event).await.is_err() {
                    return;
                }
                // A resumed run appends after an old run_end: only a final one closes.
                if index + 1 == count && matches!(line.event, LogEvent::RunEnd(_)) {
                    return;
                }
            }
        }
        if tx.is_closed() {
            return;
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

async fn replay_task(path: PathBuf, from_step: u64, speed: f64, tx: mpsc::Sender<SseEvent>) {
    let mut tailer = Tailer::new(path);
    let lines = match tailer.poll().await {
        Ok(lines) => runs::parse_lines(lines),
        Err(_) => Vec::new(),
    };
    let mut prev_ts: Option<f64> = None;
    for line in lines {
        if !wanted(&line.event, from_step) {
            continue;
        }
        let Some(event) = to_sse(&line) else { continue };
        // run_start is setup, not part of the timeline: pacing from it would stall every seek.
        if matches!(line.event, LogEvent::RunStart(_)) {
            prev_ts = None;
        } else if let Some(ts) = line.event.ts() {
            if let Some(prev) = prev_ts {
                tokio::time::sleep(replay::delay_between(prev, ts, speed)).await;
            }
            prev_ts = Some(ts);
        }
        if tx.send(event).await.is_err() {
            return;
        }
    }
    let _ = tx
        .send(SseEvent::default().event("replay_end").data("{}"))
        .await;
}
