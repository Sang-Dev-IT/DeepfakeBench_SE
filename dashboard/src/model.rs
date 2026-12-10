//! Typed view of the events written by `training/dashboard_sink.py` (schema v1).
//! Unknown event types and unknown fields are ignored so newer logs still load.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type Scalars = BTreeMap<String, Option<f64>>;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LogEvent {
    RunStart(RunStart),
    Train(Train),
    Test(Test),
    /// The same fixed pictures scored again at an evaluation (see `training/dashboard_sink.py`).
    Probe(Probe),
    RunEnd(RunEnd),
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunStart {
    #[serde(default)]
    pub ts: f64,
    #[serde(default)]
    pub run_id: String,
    pub model: Option<String>,
    #[serde(default)]
    pub train_dataset: Vec<String>,
    #[serde(default)]
    pub test_dataset: Vec<String>,
    pub epochs: Option<u64>,
    pub steps_per_epoch: Option<u64>,
    pub batch_size: Option<u64>,
    pub resolution: Option<u64>,
    /// Set only by the fixture generator; real training never writes it.
    #[serde(default)]
    pub synthetic: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Train {
    #[serde(default)]
    pub ts: f64,
    pub epoch: u64,
    pub step: u64,
    pub lr: Option<f64>,
    #[serde(default)]
    pub loss: Scalars,
    #[serde(default)]
    pub metric: Scalars,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Roc {
    pub fpr: Vec<f64>,
    pub tpr: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Confusion {
    pub tn: u64,
    pub fp: u64,
    #[serde(rename = "fn")]
    pub fn_: u64,
    pub tp: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Test {
    #[serde(default)]
    pub ts: f64,
    pub dataset: String,
    pub epoch: u64,
    pub step: u64,
    #[serde(default)]
    pub is_best: bool,
    pub acc: Option<f64>,
    pub auc: Option<f64>,
    pub eer: Option<f64>,
    pub ap: Option<f64>,
    pub video_auc: Option<f64>,
    pub acc_real: Option<f64>,
    pub acc_fake: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc: Option<Roc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confusion: Option<Confusion>,
}

impl Test {
    /// Copy without the (large) ROC curve and confusion matrix, for time series.
    pub fn slim(&self) -> Test {
        Test {
            roc: None,
            confusion: None,
            ..self.clone()
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ProbeItem {
    pub id: String,
    /// Probability of "fake" at that moment of training.
    pub prob: f64,
    /// Per-cell evidence, rows top to bottom; cells + `bias` give the fake-vs-real logit.
    pub grid: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Probe {
    #[serde(default)]
    pub ts: f64,
    #[serde(default)]
    pub dataset: String,
    pub epoch: u64,
    pub step: u64,
    #[serde(default)]
    pub bias: f64,
    #[serde(default)]
    pub items: Vec<ProbeItem>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunEnd {
    #[serde(default)]
    pub ts: f64,
    #[serde(default)]
    pub status: String,
}

impl LogEvent {
    pub fn ts(&self) -> Option<f64> {
        match self {
            LogEvent::RunStart(e) => Some(e.ts),
            LogEvent::Train(e) => Some(e.ts),
            LogEvent::Test(e) => Some(e.ts),
            LogEvent::Probe(e) => Some(e.ts),
            LogEvent::RunEnd(e) => Some(e.ts),
            LogEvent::Unknown => None,
        }
    }

    pub fn step(&self) -> Option<u64> {
        match self {
            LogEvent::Train(e) => Some(e.step),
            LogEvent::Test(e) => Some(e.step),
            LogEvent::Probe(e) => Some(e.step),
            _ => None,
        }
    }

    /// SSE event name; `None` for events the dashboard does not forward.
    pub fn name(&self) -> Option<&'static str> {
        match self {
            LogEvent::RunStart(_) => Some("run_start"),
            LogEvent::Train(_) => Some("train"),
            LogEvent::Test(_) => Some("test"),
            LogEvent::RunEnd(_) => Some("run_end"),
            // Fetched from /api/runs/:id/probes: far too bulky to push to every viewer.
            LogEvent::Probe(_) | LogEvent::Unknown => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> LogEvent {
        serde_json::from_str(line).expect("valid event")
    }

    #[test]
    fn parses_train_with_null_scalars() {
        let ev = parse(
            r#"{"v":1,"run_id":"r","ts":1.5,"type":"train","epoch":1,"step":40,"lr":0.0002,
                "loss":{"overall":0.5,"bad":null},"metric":{"acc":0.75}}"#,
        );
        match ev {
            LogEvent::Train(t) => {
                assert_eq!((t.epoch, t.step), (1, 40));
                assert_eq!(t.loss["overall"], Some(0.5));
                assert_eq!(t.loss["bad"], None);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn parses_test_with_curves_and_fn_keyword() {
        let ev = parse(
            r#"{"type":"test","dataset":"D","epoch":0,"step":9,"is_best":true,"auc":0.9,
                "roc":{"fpr":[0,1],"tpr":[0,1]},"confusion":{"tn":2,"fp":1,"fn":1,"tp":2}}"#,
        );
        let LogEvent::Test(t) = ev else {
            panic!("not a test event")
        };
        assert!(t.is_best);
        assert_eq!(t.confusion.as_ref().map(|c| c.fn_), Some(1));
        let slim = t.slim();
        assert!(slim.roc.is_none() && slim.confusion.is_none());
        assert_eq!(slim.auc, Some(0.9));
    }

    #[test]
    fn parses_a_probe_event() {
        let ev = parse(
            r#"{"type":"probe","dataset":"D","epoch":2,"step":30,"bias":-0.5,
                "items":[{"id":"probe-0","prob":0.25,"grid":[[1.0,-1.0],[0.0,0.5]]}]}"#,
        );
        let LogEvent::Probe(p) = ev else {
            panic!("not a probe")
        };
        assert_eq!((p.epoch, p.step, p.items.len()), (2, 30, 1));
        assert_eq!(p.items[0].grid[0][1], -1.0);
        assert_eq!(p.bias, -0.5);
    }

    #[test]
    fn unknown_event_type_and_extra_fields_are_tolerated() {
        assert!(matches!(
            parse(r#"{"type":"from_the_future","x":1}"#),
            LogEvent::Unknown
        ));
        assert!(matches!(
            parse(r#"{"type":"run_end","status":"exited","new_field":[1,2]}"#),
            LogEvent::RunEnd(_)
        ));
    }

    #[test]
    fn run_start_defaults() {
        let LogEvent::RunStart(r) = parse(r#"{"type":"run_start","model":"xception"}"#) else {
            panic!("not run_start")
        };
        assert!(!r.synthetic);
        assert!(r.train_dataset.is_empty());
    }
}
