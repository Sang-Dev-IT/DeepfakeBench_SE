use crate::error::AppError;
use crate::model::{LogEvent, Probe, Test, Train};
use crate::runs::{self, DatasetResult, LogLine, RunDir, RunSummary};
use crate::state::AppState;
use axum::{
    extract::{Path, Query, State},
    Json,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BTreeMap;

pub(crate) async fn load_run(
    state: &AppState,
    id: &str,
) -> Result<(RunDir, Vec<LogLine>), AppError> {
    let run = runs::find(&state.cfg.runs_dir, id)
        .ok_or_else(|| AppError::NotFound(format!("run '{id}' not found")))?;
    let lines = runs::load_log(&run).await?;
    Ok((run, lines))
}

pub async fn list(State(state): State<AppState>) -> Result<Json<Vec<RunSummary>>, AppError> {
    let mut out = Vec::new();
    for run in runs::discover(&state.cfg.runs_dir) {
        match runs::load_log(&run).await {
            Ok(lines) => {
                let age = runs::age_secs(&run).await;
                out.push(runs::summarize(
                    &run.id,
                    &lines,
                    age,
                    state.cfg.live_window_secs,
                ));
            }
            Err(err) => tracing::warn!(run = %run.id, %err, "skipping unreadable run"),
        }
    }
    out.sort_by(|a, b| b.last_ts.partial_cmp(&a.last_ts).unwrap_or(Ordering::Equal));
    Ok(Json(out))
}

#[derive(Debug, Deserialize)]
pub struct MetricsQuery {
    #[serde(default)]
    from_step: u64,
    max_points: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct MetricsResponse {
    run_id: String,
    train: Vec<Train>,
    test: Vec<Test>,
}

/// Keep at most `max` evenly spaced items, always including the last one.
fn thin<T: Clone>(items: Vec<T>, max: Option<usize>) -> Vec<T> {
    let Some(max) = max.map(|m| m.clamp(2, 100_000)) else {
        return items;
    };
    if items.len() <= max {
        return items;
    }
    // max >= 2 and len > max, so the indices are distinct and end exactly on the last item.
    let last = items.len() - 1;
    (0..max)
        .map(|i| items[i * last / (max - 1)].clone())
        .collect()
}

pub async fn metrics(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(query): Query<MetricsQuery>,
) -> Result<Json<MetricsResponse>, AppError> {
    let (_, lines) = load_run(&state, &id).await?;
    let mut train = Vec::new();
    let mut test = Vec::new();
    for line in &lines {
        match &line.event {
            LogEvent::Train(t) if t.step >= query.from_step => train.push(t.clone()),
            LogEvent::Test(t) if t.step >= query.from_step => test.push(t.slim()),
            _ => {}
        }
    }
    Ok(Json(MetricsResponse {
        run_id: id,
        train: thin(train, query.max_points),
        test,
    }))
}

#[derive(Debug, Serialize)]
pub struct ProbesResponse {
    run_id: String,
    dataset: Option<String>,
    probes: Vec<Probe>,
}

/// The fixed pictures scored at every evaluation, oldest first. Their images are served by
/// the samples routes under the dataset name `probe`.
pub async fn probes(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<ProbesResponse>, AppError> {
    let (_, lines) = load_run(&state, &id).await?;
    let probes: Vec<Probe> = lines
        .iter()
        .filter_map(|line| match &line.event {
            LogEvent::Probe(p) => Some(p.clone()),
            _ => None,
        })
        .collect();
    let dataset = probes.first().map(|p| p.dataset.clone());
    Ok(Json(ProbesResponse {
        run_id: id,
        dataset,
        probes,
    }))
}

#[derive(Debug, Serialize)]
pub struct ResultsResponse {
    run_id: String,
    synthetic: bool,
    datasets: BTreeMap<String, DatasetResult>,
}

pub async fn results(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<ResultsResponse>, AppError> {
    let (_, lines) = load_run(&state, &id).await?;
    let synthetic = runs::summarize(&id, &lines, None, 0).synthetic;
    Ok(Json(ResultsResponse {
        run_id: id,
        synthetic,
        datasets: runs::dataset_results(&lines),
    }))
}

#[derive(Debug, Serialize)]
pub struct CompareRow {
    run_id: String,
    model: Option<String>,
    dataset: String,
    synthetic: bool,
    step: u64,
    auc: Option<f64>,
    acc: Option<f64>,
    eer: Option<f64>,
    ap: Option<f64>,
}

/// One row per (run, dataset): the best evaluation if the trainer flagged one, else the latest.
pub async fn compare(State(state): State<AppState>) -> Result<Json<Vec<CompareRow>>, AppError> {
    let mut rows = Vec::new();
    for run in runs::discover(&state.cfg.runs_dir) {
        let Ok(lines) = runs::load_log(&run).await else {
            continue;
        };
        let summary = runs::summarize(&run.id, &lines, None, 0);
        for (dataset, result) in runs::dataset_results(&lines) {
            let test = result.best.as_ref().unwrap_or(&result.latest);
            rows.push(CompareRow {
                run_id: run.id.clone(),
                model: summary.model.clone(),
                dataset,
                synthetic: summary.synthetic,
                step: test.step,
                auc: test.auc,
                acc: test.acc,
                eer: test.eer,
                ap: test.ap,
            });
        }
    }
    rows.sort_by(|a, b| {
        (a.synthetic, &a.dataset, &a.run_id).cmp(&(b.synthetic, &b.dataset, &b.run_id))
    });
    Ok(Json(rows))
}

#[cfg(test)]
mod tests {
    use super::thin;

    #[test]
    fn thin_keeps_last_and_respects_limit() {
        let v: Vec<u32> = (0..1000).collect();
        let t = thin(v, Some(100));
        assert!(t.len() <= 101);
        assert_eq!(t.first(), Some(&0));
        assert_eq!(t.last(), Some(&999));
    }

    #[test]
    fn thin_is_a_noop_when_small_or_unset() {
        assert_eq!(thin(vec![1, 2, 3], Some(10)), vec![1, 2, 3]);
        assert_eq!(thin(vec![1, 2, 3], None), vec![1, 2, 3]);
        assert_eq!(thin((0..10).collect::<Vec<_>>(), Some(0)).len(), 2); // clamped to 2
    }
}
