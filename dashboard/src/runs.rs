//! Discovering runs on disk and summarising their event logs.

use crate::model::{LogEvent, Test};
use crate::tail::Tailer;
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub const METRICS_FILE: &str = "metrics.jsonl";
const MAX_DEPTH: usize = 3;

#[derive(Debug, Clone)]
pub struct RunDir {
    pub id: String,
    pub path: PathBuf,
}

impl RunDir {
    pub fn metrics_path(&self) -> PathBuf {
        self.path.join(METRICS_FILE)
    }
}

/// An event plus the exact JSON line it came from (forwarded verbatim over SSE).
#[derive(Debug, Clone)]
pub struct LogLine {
    pub event: LogEvent,
    pub raw: String,
}

/// Run directories under `root` (the first one wins when two share a name).
/// The run id is the directory name, so URL ids are only ever compared against
/// this list and never joined onto a path.
pub fn discover(root: &Path) -> Vec<RunDir> {
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    walk(root, 0, &mut found, &mut seen);
    found
}

fn walk(dir: &Path, depth: usize, found: &mut Vec<RunDir>, seen: &mut HashSet<String>) {
    if depth > MAX_DEPTH {
        return;
    }
    if dir.join(METRICS_FILE).is_file() {
        if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
            if seen.insert(name.to_string()) {
                found.push(RunDir {
                    id: name.to_string(),
                    path: dir.to_path_buf(),
                });
            }
        }
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut subdirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    subdirs.sort();
    for sub in subdirs {
        walk(&sub, depth + 1, found, seen);
    }
}

pub fn find(root: &Path, id: &str) -> Option<RunDir> {
    discover(root).into_iter().find(|run| run.id == id)
}

/// Lines that are not valid events (torn writes, foreign content) are skipped.
pub fn parse_lines(lines: impl IntoIterator<Item = String>) -> Vec<LogLine> {
    lines
        .into_iter()
        .filter_map(|raw| {
            serde_json::from_str::<LogEvent>(&raw)
                .ok()
                .map(|event| LogLine { event, raw })
        })
        .collect()
}

pub async fn load_log(run: &RunDir) -> std::io::Result<Vec<LogLine>> {
    let mut tailer = Tailer::new(run.metrics_path());
    Ok(parse_lines(tailer.poll().await?))
}

pub async fn age_secs(run: &RunDir) -> Option<u64> {
    let modified = tokio::fs::metadata(run.metrics_path())
        .await
        .ok()?
        .modified()
        .ok()?;
    SystemTime::now()
        .duration_since(modified)
        .ok()
        .map(|d| d.as_secs())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RunStatus {
    /// Still being written to.
    Live,
    /// The trainer process exited and wrote run_end.
    Finished,
    /// No run_end and no recent writes: the process was probably killed.
    Stale,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunSummary {
    pub id: String,
    pub model: Option<String>,
    pub train_dataset: Vec<String>,
    pub test_dataset: Vec<String>,
    pub epochs: Option<u64>,
    pub steps_per_epoch: Option<u64>,
    pub status: RunStatus,
    pub last_epoch: Option<u64>,
    pub last_step: Option<u64>,
    pub started_ts: Option<f64>,
    pub last_ts: Option<f64>,
    pub synthetic: bool,
    pub has_results: bool,
    pub has_probes: bool,
}

pub fn summarize(
    id: &str,
    lines: &[LogLine],
    age_secs: Option<u64>,
    live_window_secs: u64,
) -> RunSummary {
    let mut summary = RunSummary {
        id: id.to_string(),
        model: None,
        train_dataset: Vec::new(),
        test_dataset: Vec::new(),
        epochs: None,
        steps_per_epoch: None,
        status: RunStatus::Stale,
        last_epoch: None,
        last_step: None,
        started_ts: None,
        last_ts: None,
        synthetic: false,
        has_results: false,
        has_probes: false,
    };
    let mut ended = false;
    for line in lines {
        if let Some(ts) = line.event.ts() {
            summary.last_ts = Some(ts);
        }
        match &line.event {
            LogEvent::RunStart(start) => {
                summary.started_ts.get_or_insert(start.ts);
                summary.model = start.model.clone();
                summary.train_dataset = start.train_dataset.clone();
                summary.test_dataset = start.test_dataset.clone();
                summary.epochs = start.epochs;
                summary.steps_per_epoch = start.steps_per_epoch;
                summary.synthetic = start.synthetic;
                ended = false;
            }
            LogEvent::Train(train) => {
                summary.last_epoch = Some(train.epoch);
                summary.last_step = Some(train.step);
                ended = false;
            }
            LogEvent::Test(_) => {
                summary.has_results = true;
                ended = false;
            }
            LogEvent::Probe(_) => {
                summary.has_probes = true;
                ended = false;
            }
            LogEvent::RunEnd(_) => ended = true,
            LogEvent::Unknown => {}
        }
    }
    summary.status = if ended {
        RunStatus::Finished
    } else if age_secs.is_some_and(|age| age <= live_window_secs) {
        RunStatus::Live
    } else {
        RunStatus::Stale
    };
    summary
}

#[derive(Debug, Clone, Serialize)]
pub struct DatasetResult {
    pub latest: Test,
    /// Last evaluation flagged `is_best` by the trainer.
    pub best: Option<Test>,
}

pub fn dataset_results(lines: &[LogLine]) -> BTreeMap<String, DatasetResult> {
    let mut out: BTreeMap<String, DatasetResult> = BTreeMap::new();
    for line in lines {
        if let LogEvent::Test(test) = &line.event {
            let entry = out
                .entry(test.dataset.clone())
                .or_insert_with(|| DatasetResult {
                    latest: test.clone(),
                    best: None,
                });
            entry.latest = test.clone();
            if test.is_best {
                entry.best = Some(test.clone());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(raw: &[&str]) -> Vec<LogLine> {
        parse_lines(raw.iter().map(|s| s.to_string()))
    }

    const START: &str =
        r#"{"type":"run_start","ts":1.0,"model":"xception","epochs":3,"synthetic":true}"#;
    const TRAIN: &str = r#"{"type":"train","ts":2.0,"epoch":0,"step":10,"loss":{},"metric":{}}"#;
    const END: &str = r#"{"type":"run_end","ts":3.0,"status":"exited"}"#;

    #[test]
    fn finished_when_last_event_is_run_end() {
        let s = summarize("r", &lines(&[START, TRAIN, END]), Some(100_000), 30);
        assert_eq!(s.status, RunStatus::Finished);
        assert_eq!(
            (s.last_step, s.model.as_deref(), s.synthetic),
            (Some(10), Some("xception"), true)
        );
    }

    #[test]
    fn live_when_recent_and_stale_when_old() {
        let log = lines(&[START, TRAIN]);
        assert_eq!(summarize("r", &log, Some(5), 30).status, RunStatus::Live);
        assert_eq!(summarize("r", &log, Some(500), 30).status, RunStatus::Stale);
        assert_eq!(summarize("r", &log, None, 30).status, RunStatus::Stale);
    }

    #[test]
    fn resumed_run_after_run_end_is_not_finished() {
        let log = lines(&[START, END, TRAIN]);
        assert_eq!(summarize("r", &log, Some(1), 30).status, RunStatus::Live);
    }

    #[test]
    fn malformed_and_unknown_lines_are_skipped() {
        let log = lines(&["not json", START, r#"{"type":"future"}"#, "{"]);
        assert_eq!(log.len(), 2); // run_start + Unknown
        assert!(summarize("r", &log, Some(1), 30).model.is_some());
    }

    #[test]
    fn dataset_results_track_latest_and_best() {
        let log = lines(&[
            r#"{"type":"test","dataset":"D","epoch":0,"step":1,"is_best":true,"auc":0.7}"#,
            r#"{"type":"test","dataset":"D","epoch":1,"step":2,"is_best":false,"auc":0.6}"#,
            r#"{"type":"test","dataset":"E","epoch":1,"step":2,"is_best":true,"auc":0.9}"#,
        ]);
        let res = dataset_results(&log);
        assert_eq!(res["D"].latest.auc, Some(0.6));
        assert_eq!(res["D"].best.as_ref().and_then(|t| t.auc), Some(0.7));
        assert_eq!(res["E"].best.as_ref().and_then(|t| t.auc), Some(0.9));
    }

    #[test]
    fn discover_finds_nested_runs_and_ignores_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let run = dir.path().join("training").join("xception_2026");
        std::fs::create_dir_all(&run).unwrap();
        std::fs::write(run.join(METRICS_FILE), "").unwrap();
        std::fs::create_dir_all(dir.path().join("empty")).unwrap();
        let runs = discover(dir.path());
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].id, "xception_2026");
        assert!(find(dir.path(), "xception_2026").is_some());
        assert!(find(dir.path(), "..").is_none());
    }
}
