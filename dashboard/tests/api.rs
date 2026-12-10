//! HTTP-level tests: build the real router over a temp runs directory.

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
    Router,
};
use deepfake_dashboard::{config::Config, routes, state::AppState};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};
use tower::ServiceExt;

const RUN_ID: &str = "xception_2026-01-01-00-00-00";
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n-not-really-a-picture-but-has-the-signature";

struct Env {
    _dir: tempfile::TempDir,
    run_dir: PathBuf,
    app: Router,
}

fn train_line(step: u64, ts: f64) -> String {
    json!({"v":1,"run_id":RUN_ID,"ts":ts,"type":"train","epoch":step / 100,"step":step,"lr":0.0002,
           "loss":{"overall": 1.0 - step as f64 / 200.0}, "metric":{"acc": 0.5 + step as f64 / 400.0}})
    .to_string()
}

fn test_line(step: u64, ts: f64, auc: f64, is_best: bool) -> String {
    json!({"v":1,"run_id":RUN_ID,"ts":ts,"type":"test","dataset":"RealFake140k","epoch":0,"step":step,
           "is_best":is_best,"acc":0.7,"auc":auc,"eer":0.2,"ap":0.8,"video_auc":auc,
           "acc_real":0.7,"acc_fake":0.7,
           "roc":{"fpr":[0.0,0.2,1.0],"tpr":[0.0,0.8,1.0]},
           "confusion":{"tn":7,"fp":3,"fn":1,"tp":9}})
    .to_string()
}

fn run_start() -> String {
    json!({"v":1,"run_id":RUN_ID,"ts":100.0,"type":"run_start","model":"xception",
           "train_dataset":["RealFake140k"],"test_dataset":["RealFake140k"],
           "epochs":2,"steps_per_epoch":100,"synthetic":true})
    .to_string()
}

fn run_end() -> String {
    json!({"v":1,"run_id":RUN_ID,"ts":102.0,"type":"run_end","status":"exited"}).to_string()
}

/// run_start, trains at steps 0,10..90, tests at 50 (best) and 90, a garbage line, run_end.
fn full_log() -> String {
    let mut lines = vec![run_start()];
    for i in 0..10u64 {
        lines.push(train_line(i * 10, 100.1 + i as f64 * 0.1));
        if i == 5 {
            lines.push(test_line(50, 100.65, 0.8, true));
        }
        if i == 4 {
            lines.push("this is not json".to_string());
        }
    }
    lines.push(test_line(90, 101.1, 0.7, false));
    lines.push(run_end());
    lines.join("\n") + "\n"
}

fn setup(log: &str) -> Env {
    let dir = tempfile::tempdir().unwrap();
    let run_dir = dir.path().join("training").join(RUN_ID);
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::write(run_dir.join("metrics.jsonl"), log).unwrap();
    let cfg = Config::for_tests(dir.path().to_path_buf(), dir.path().join("no-web"));
    Env {
        app: routes::router(AppState::new(cfg)),
        run_dir,
        _dir: dir,
    }
}

async fn send(app: &Router, uri: &str) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let req = Request::builder().uri(uri).body(Body::empty()).unwrap();
    let resp = tokio::time::timeout(Duration::from_secs(5), app.clone().oneshot(req))
        .await
        .expect("response headers in time")
        .unwrap();
    let (parts, body) = resp.into_parts();
    let bytes = tokio::time::timeout(Duration::from_secs(8), body.collect())
        .await
        .expect("body finished in time")
        .unwrap()
        .to_bytes();
    (parts.status, parts.headers, bytes.to_vec())
}

async fn get_json(app: &Router, uri: &str) -> (StatusCode, Value) {
    let (status, _, body) = send(app, uri).await;
    (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
}

/// (event name, data) pairs, ignoring keep-alive comments.
fn sse_events(body: &[u8]) -> Vec<(String, String)> {
    String::from_utf8_lossy(body)
        .replace("\r\n", "\n")
        .split("\n\n")
        .filter_map(|block| {
            let mut name = None;
            let mut data = None;
            for line in block.lines() {
                if let Some(v) = line.strip_prefix("event:") {
                    name = Some(v.trim().to_string());
                } else if let Some(v) = line.strip_prefix("data:") {
                    data = Some(v.trim().to_string());
                }
            }
            Some((name?, data.unwrap_or_default()))
        })
        .collect()
}

fn names(events: &[(String, String)]) -> Vec<&str> {
    events.iter().map(|(n, _)| n.as_str()).collect()
}

#[tokio::test]
async fn static_files_are_revalidated_so_ui_updates_show_up() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("index.html"), "<p>hi</p>").unwrap();
    let cfg = Config::for_tests(dir.path().to_path_buf(), dir.path().to_path_buf());
    let app = routes::router(AppState::new(cfg));
    let (status, headers, _) = send(&app, "/index.html").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers[header::CACHE_CONTROL], "no-cache");
}

/// Stand-in for dashboard/sidecar/server.py on a random loopback port.
async fn fake_sidecar() -> String {
    use axum::{
        body::Bytes,
        extract::Query,
        routing::{get, post},
        Json,
    };
    use std::collections::HashMap;

    async fn models() -> Json<Value> {
        Json(json!({"device":"cpu","models":[{"name":"xception","run":"r1","resolution":256}]}))
    }
    async fn infer(
        Query(q): Query<HashMap<String, String>>,
        body: Bytes,
    ) -> (StatusCode, Json<Value>) {
        if q["model"] != "xception" {
            let msg = format!("model \"{}\" is not loaded", q["model"]);
            return (StatusCode::NOT_FOUND, Json(json!({ "error": msg })));
        }
        let reply = json!({"model":"xception","run":"r1","prob_fake":0.9,"label":"fake",
                           "latency_ms":1.0,"device":"cpu","received_bytes":body.len()});
        (StatusCode::OK, Json(reply))
    }

    let app = Router::new()
        .route("/models", get(models))
        .route("/infer", post(infer));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

fn app_with_sidecar(url: &str) -> (tempfile::TempDir, Router) {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = Config::for_tests(dir.path().to_path_buf(), dir.path().join("no-web"));
    cfg.sidecar_url = url.to_string();
    (dir, routes::router(AppState::new(cfg)))
}

async fn post_infer(app: &Router, file: Option<&[u8]>, model: &str) -> (StatusCode, Value) {
    let mut body = Vec::new();
    write!(
        body,
        "--XB\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n"
    )
    .unwrap();
    if let Some(bytes) = file {
        write!(
            body,
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n\r\n"
        )
        .unwrap();
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--XB--\r\n");
    let req = Request::builder()
        .method("POST")
        .uri("/api/infer")
        .header(header::CONTENT_TYPE, "multipart/form-data; boundary=XB")
        .body(Body::from(body))
        .unwrap();
    let resp = tokio::time::timeout(Duration::from_secs(10), app.clone().oneshot(req))
        .await
        .expect("answer in time")
        .unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn infer_forwards_the_image_and_marks_the_result_as_live() {
    let (_dir, app) = app_with_sidecar(&fake_sidecar().await);
    let (status, body) = post_infer(&app, Some(PNG), "xception").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["source"], "live");
    assert_eq!(body["prob_fake"], 0.9);
    assert_eq!(body["received_bytes"], PNG.len());
}

#[tokio::test]
async fn infer_rejects_bad_uploads_without_calling_the_model() {
    let (_dir, app) = app_with_sidecar(&fake_sidecar().await);
    let (status, _) = post_infer(&app, Some(b"<svg onload=alert(1)>"), "xception").await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    let mut huge = PNG.to_vec();
    huge.resize(5 * 1024 * 1024 + 1, 0);
    let (status, _) = post_infer(&app, Some(&huge), "xception").await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);

    let (status, _) = post_infer(&app, None, "xception").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, _) = post_infer(&app, Some(PNG), "../etc").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn infer_passes_through_an_unknown_model() {
    let (_dir, app) = app_with_sidecar(&fake_sidecar().await);
    let (status, body) = post_infer(&app, Some(PNG), "effort").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(body["error"].as_str().unwrap().contains("not loaded"));
}

#[tokio::test]
async fn infer_without_a_sidecar_says_so_instead_of_inventing_a_score() {
    let (_dir, app) = app_with_sidecar("http://127.0.0.1:1");
    let (status, body) = post_infer(&app, Some(PNG), "xception").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["sidecar"], "down");
    assert!(body.get("prob_fake").is_none());
}

#[tokio::test]
async fn health_reports_whether_the_sidecar_is_up() {
    let (_dir, app) = app_with_sidecar(&fake_sidecar().await);
    let (_, body) = get_json(&app, "/api/health").await;
    assert_eq!(body["sidecar"]["up"], true);
    assert_eq!(body["sidecar"]["models"][0]["run"], "r1");

    let (_dir, app) = app_with_sidecar("http://127.0.0.1:1");
    let (_, body) = get_json(&app, "/api/health").await;
    assert_eq!(body["sidecar"]["up"], false);
}

async fn status_with_headers(app: &Router, method: &str, headers: &[(&str, &str)]) -> StatusCode {
    let uri = if method == "POST" {
        "/api/infer"
    } else {
        "/api/health"
    };
    let mut req = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        req = req.header(*name, *value);
    }
    app.clone()
        .oneshot(req.body(Body::empty()).unwrap())
        .await
        .unwrap()
        .status()
}

#[tokio::test]
async fn foreign_host_names_and_cross_site_posts_are_refused() {
    let env = setup(&full_log());
    for ok in ["127.0.0.1:8080", "localhost:8137", "[::1]:80", "LOCALHOST"] {
        let status = status_with_headers(&env.app, "GET", &[("host", ok)]).await;
        assert_eq!(status, StatusCode::OK, "{ok}");
    }
    // DNS rebinding: a foreign name that resolves to this machine.
    for bad in ["evil.example:8080", "127.0.0.1.evil.example"] {
        let status = status_with_headers(&env.app, "GET", &[("host", bad)]).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{bad}");
    }
    for (origin, refused) in [
        ("http://evil.example", true),
        ("null", true),
        ("http://127.0.0.1:8080", false),
    ] {
        let headers = [("host", "127.0.0.1:8080"), ("origin", origin)];
        let status = status_with_headers(&env.app, "POST", &headers).await;
        assert_eq!(status == StatusCode::FORBIDDEN, refused, "{origin}");
    }
}

#[tokio::test]
async fn a_carriage_return_inside_a_line_does_not_kill_the_stream() {
    let line = train_line(5, 100.5).replacen(',', ",\r", 1);
    let env = setup(&format!("{}\n{line}\n{}\n", run_start(), run_end()));
    let (_, _, body) = send(
        &env.app,
        &format!("/api/runs/{RUN_ID}/stream?mode=replay&speed=100"),
    )
    .await;
    assert_eq!(
        names(&sse_events(&body)),
        vec!["run_start", "train", "run_end", "replay_end"]
    );
}

#[tokio::test]
async fn live_stream_continues_past_an_older_run_end() {
    let log = format!("{}\n{}\n{}\n", run_start(), run_end(), train_line(5, 103.0));
    let env = setup(&log);
    let req = Request::builder()
        .uri(format!("/api/runs/{RUN_ID}/stream"))
        .body(Body::empty())
        .unwrap();
    let mut body = env.app.clone().oneshot(req).await.unwrap().into_body();
    let mut seen = String::new();
    tokio::time::timeout(Duration::from_secs(2), async {
        while !seen.contains("event: train") {
            let frame = body.frame().await.expect("stream still open").unwrap();
            if let Ok(data) = frame.into_data() {
                seen.push_str(&String::from_utf8_lossy(&data));
            }
        }
    })
    .await
    .expect("events after an old run_end are delivered");
}

#[tokio::test]
async fn image_urls_survive_run_names_with_url_characters() {
    let dir = tempfile::tempdir().unwrap();
    let run_dir = dir.path().join("xception_lr#2 50%");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::write(run_dir.join("metrics.jsonl"), full_log()).unwrap();
    std::fs::write(run_dir.join("ok.png"), PNG).unwrap();
    write_samples(
        &run_dir,
        json!([{"id":"RealFake140k-1","path":"ok.png","label":1,"prob":0.9,"correct":true}]),
    );
    let cfg = Config::for_tests(dir.path().to_path_buf(), dir.path().join("no-web"));
    let app = routes::router(AppState::new(cfg));

    let (status, listing) = get_json(
        &app,
        "/api/runs/xception_lr%232%2050%25/samples/RealFake140k",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let url = listing["samples"][0]["image_url"].as_str().unwrap();
    assert!(!url.contains('#') && !url.contains(' '), "{url}");
    let (status, _, body) = send(&app, url).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, PNG);
}

fn probe_line(step: u64, epoch: u64, probs: [f64; 2]) -> String {
    let item = |n: usize, p: f64| json!({"id": format!("probe-{n}"), "prob": p, "grid": [[0.5, -0.2], [0.1, 0.0]]});
    json!({"v":1,"run_id":RUN_ID,"ts":100.0 + step as f64 / 100.0,"type":"probe","dataset":"RealFake140k",
           "epoch":epoch,"step":step,"bias":-0.3,"items":[item(0, probs[0]), item(1, probs[1])]})
    .to_string()
}

fn log_with_probes() -> String {
    format!(
        "{}\n{}\n{}\n{}\n{}\n",
        run_start(),
        train_line(10, 100.1),
        probe_line(20, 0, [0.4, 0.6]),
        probe_line(40, 1, [0.1, 0.9]),
        run_end()
    )
}

#[tokio::test]
async fn probes_come_back_in_order_with_their_grids() {
    let env = setup(&log_with_probes());
    let (status, body) = get_json(&env.app, &format!("/api/runs/{RUN_ID}/probes")).await;
    assert_eq!(status, StatusCode::OK);
    let probes = body["probes"].as_array().unwrap();
    assert_eq!(probes.len(), 2);
    assert_eq!(
        (probes[0]["epoch"].clone(), probes[1]["step"].clone()),
        (json!(0), json!(40))
    );
    assert_eq!(probes[1]["items"][1]["prob"], 0.9);
    assert_eq!(probes[0]["items"][0]["grid"][0][1], -0.2);
    assert_eq!(probes[0]["bias"], -0.3);
    assert_eq!(body["dataset"], "RealFake140k");
}

#[tokio::test]
async fn a_run_without_probes_answers_with_an_empty_list() {
    let env = setup(&full_log());
    let (status, body) = get_json(&env.app, &format!("/api/runs/{RUN_ID}/probes")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["probes"].as_array().unwrap().len(), 0);
    let (status, _) = get_json(&env.app, "/api/runs/nope/probes").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn runs_say_whether_they_have_probes_and_streams_leave_them_out() {
    let env = setup(&log_with_probes());
    let (_, runs) = get_json(&env.app, "/api/runs").await;
    assert_eq!(runs[0]["has_probes"], true);
    let (_, plain) = get_json(&setup(&full_log()).app, "/api/runs").await;
    assert_eq!(plain[0]["has_probes"], false);

    let (_, _, body) = send(
        &env.app,
        &format!("/api/runs/{RUN_ID}/stream?mode=replay&speed=100"),
    )
    .await;
    assert_eq!(
        names(&sse_events(&body)),
        vec!["run_start", "train", "run_end", "replay_end"],
        "probe events are fetched from /probes, not pushed over the stream"
    );
}

#[tokio::test]
async fn health_reports_ok() {
    let env = setup(&full_log());
    let (status, body) = get_json(&env.app, "/api/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "ok");
    assert_eq!(body["runs"], 1);
}

#[tokio::test]
async fn runs_list_summarises_the_run_and_skips_garbage_lines() {
    let env = setup(&full_log());
    let (status, body) = get_json(&env.app, "/api/runs").await;
    assert_eq!(status, StatusCode::OK);
    let run = &body[0];
    assert_eq!(run["id"], RUN_ID);
    assert_eq!(run["status"], "finished");
    assert_eq!(run["model"], "xception");
    assert_eq!(run["last_step"], 90);
    assert_eq!(run["synthetic"], true);
    assert_eq!(run["has_results"], true);
}

#[tokio::test]
async fn metrics_support_from_step_and_thinning() {
    let env = setup(&full_log());
    let base = format!("/api/runs/{RUN_ID}/metrics");

    let (_, all) = get_json(&env.app, &base).await;
    assert_eq!(all["train"].as_array().unwrap().len(), 10);
    assert_eq!(all["test"].as_array().unwrap().len(), 2);
    assert!(
        all["test"][0].get("roc").is_none(),
        "time series must not carry curves"
    );

    let (_, tail) = get_json(&env.app, &format!("{base}?from_step=70")).await;
    let steps: Vec<u64> = tail["train"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["step"].as_u64().unwrap())
        .collect();
    assert_eq!(steps, vec![70, 80, 90]);

    let (_, thin) = get_json(&env.app, &format!("{base}?max_points=4")).await;
    let thin = thin["train"].as_array().unwrap();
    assert!(thin.len() <= 5 && thin.len() >= 2);
    assert_eq!(thin.last().unwrap()["step"], 90);
}

#[tokio::test]
async fn results_return_best_and_latest_with_curves() {
    let env = setup(&full_log());
    let (status, body) = get_json(&env.app, &format!("/api/runs/{RUN_ID}/results")).await;
    assert_eq!(status, StatusCode::OK);
    let ds = &body["datasets"]["RealFake140k"];
    assert_eq!(ds["best"]["auc"], 0.8);
    assert_eq!(ds["latest"]["auc"], 0.7);
    assert_eq!(ds["best"]["confusion"]["fn"], 1);
    assert_eq!(ds["best"]["roc"]["fpr"].as_array().unwrap().len(), 3);
    assert_eq!(body["synthetic"], true);
}

#[tokio::test]
async fn compare_lists_one_row_per_run_and_dataset() {
    let env = setup(&full_log());
    let (_, body) = get_json(&env.app, "/api/results/compare").await;
    let rows = body.as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["auc"], 0.8, "best evaluation wins over the latest");
    assert_eq!(rows[0]["model"], "xception");
}

#[tokio::test]
async fn unknown_or_hostile_run_ids_are_404() {
    let env = setup(&full_log());
    for uri in [
        "/api/runs/nope/metrics",
        "/api/runs/..%2F..%2Fetc/metrics",
        "/api/runs/..%5C..%5Cwindows/results",
        "/api/runs/nope/stream",
    ] {
        let (status, body) = get_json(&env.app, uri).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
        assert!(body["error"].is_string() || body.is_null(), "{uri}");
    }
}

#[tokio::test]
async fn replay_streams_the_whole_run_in_order_then_ends() {
    let env = setup(&full_log());
    let (status, headers, body) = send(
        &env.app,
        &format!("/api/runs/{RUN_ID}/stream?mode=replay&speed=100"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(headers[header::CONTENT_TYPE]
        .to_str()
        .unwrap()
        .starts_with("text/event-stream"));
    let events = sse_events(&body);
    let names = names(&events);
    assert_eq!(names.first(), Some(&"run_start"));
    assert_eq!(names.iter().filter(|n| **n == "train").count(), 10);
    assert_eq!(names.iter().filter(|n| **n == "test").count(), 2);
    assert_eq!(&names[names.len() - 2..], ["run_end", "replay_end"]);
    for (_, data) in &events {
        serde_json::from_str::<Value>(data).expect("every payload is valid JSON");
    }
}

#[tokio::test]
async fn replay_from_step_skips_earlier_events_but_keeps_run_start() {
    let env = setup(&full_log());
    let (_, _, body) = send(
        &env.app,
        &format!("/api/runs/{RUN_ID}/stream?mode=replay&speed=100&from_step=70"),
    )
    .await;
    let events = sse_events(&body);
    let names = names(&events);
    assert_eq!(names.first(), Some(&"run_start"));
    assert_eq!(names.iter().filter(|n| **n == "train").count(), 3);
    assert_eq!(
        names.iter().filter(|n| **n == "test").count(),
        1,
        "only the step-90 test"
    );
}

#[tokio::test]
async fn replay_after_a_seek_starts_without_waiting() {
    let env = setup(&full_log());
    // At 0.1x the longest pause is 5s: seeking must not sit out the gap since run_start.
    let req = Request::builder()
        .uri(format!(
            "/api/runs/{RUN_ID}/stream?mode=replay&speed=0.1&from_step=70"
        ))
        .body(Body::empty())
        .unwrap();
    let mut body = env.app.clone().oneshot(req).await.unwrap().into_body();
    let mut seen = String::new();
    tokio::time::timeout(Duration::from_millis(1500), async {
        while !seen.contains("event: train") {
            let frame = body.frame().await.expect("stream still open").unwrap();
            if let Ok(data) = frame.into_data() {
                seen.push_str(&String::from_utf8_lossy(&data));
            }
        }
    })
    .await
    .expect("first train event arrives without a seek delay");
}

#[tokio::test]
async fn replay_rejects_non_finite_speed() {
    let env = setup(&full_log());
    let (status, _, _) = send(
        &env.app,
        &format!("/api/runs/{RUN_ID}/stream?mode=replay&speed=NaN"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn live_stream_of_a_finished_run_sends_backlog_and_closes_after_run_end() {
    let env = setup(&full_log());
    let (_, _, body) = send(&env.app, &format!("/api/runs/{RUN_ID}/stream")).await;
    let events = sse_events(&body);
    let names = names(&events);
    assert_eq!(names.first(), Some(&"run_start"));
    assert_eq!(names.last(), Some(&"run_end"));
    assert!(!names.contains(&"replay_end"));
}

#[tokio::test]
async fn live_stream_follows_appended_lines_and_never_emits_a_torn_line() {
    let env = setup(&(run_start() + "\n"));
    let log = env.run_dir.join("metrics.jsonl");
    let writer = tokio::spawn(async move {
        let append = |text: String| {
            let mut f = std::fs::OpenOptions::new().append(true).open(&log).unwrap();
            f.write_all(text.as_bytes()).unwrap();
        };
        tokio::time::sleep(Duration::from_millis(400)).await;
        let line = train_line(5, 101.0);
        let (head, rest) = line.split_at(line.len() / 2);
        append(head.to_string()); // torn write
        tokio::time::sleep(Duration::from_millis(600)).await;
        append(format!("{rest}\n{}\n", run_end()));
    });
    let (_, _, body) = send(&env.app, &format!("/api/runs/{RUN_ID}/stream")).await;
    writer.await.unwrap();
    let events = sse_events(&body);
    assert_eq!(names(&events), vec!["run_start", "train", "run_end"]);
    let train: Value = serde_json::from_str(&events[1].1).unwrap();
    assert_eq!(train["step"], 5);
}

fn write_samples(run_dir: &Path, samples: Value) {
    let payload =
        json!({"v":1,"run_id":RUN_ID,"dataset":"RealFake140k","step":50,"samples":samples});
    std::fs::write(
        run_dir.join("samples_RealFake140k.json"),
        payload.to_string(),
    )
    .unwrap();
}

#[tokio::test]
async fn samples_never_expose_paths_and_images_are_served_only_from_allowed_roots() {
    let env = setup(&full_log());
    let outside = tempfile::tempdir().unwrap();
    std::fs::write(env.run_dir.join("ok.png"), PNG).unwrap();
    std::fs::write(env.run_dir.join("notes.txt"), b"secret").unwrap();
    std::fs::write(env.run_dir.join("fake.png"), b"<svg onload=alert(1)>").unwrap();
    std::fs::write(outside.path().join("o.png"), PNG).unwrap();
    write_samples(
        &env.run_dir,
        json!([
            {"id":"RealFake140k-1","path":"ok.png","label":1,"prob":0.97,"correct":true},
            {"id":"RealFake140k-2","path":outside.path().join("o.png").to_string_lossy(),"label":0,"prob":0.2,"correct":true},
            {"id":"RealFake140k-3","path":"notes.txt","label":0,"prob":0.1,"correct":true},
            {"id":"RealFake140k-4","path":"fake.png","label":1,"prob":0.9,"correct":true},
            {"id":"RealFake140k-5","path":"../../../../etc/passwd.png","label":1,"prob":0.9,"correct":false}
        ]),
    );

    let (status, listing) = get_json(
        &env.app,
        &format!("/api/runs/{RUN_ID}/samples/RealFake140k"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let text = listing.to_string();
    assert!(
        !text.contains("ok.png") && !text.contains("notes.txt") && !text.contains("passwd"),
        "{text}"
    );
    assert_eq!(listing["samples"].as_array().unwrap().len(), 5);
    // The browser must not be sent after files the server already knows it cannot serve.
    for i in [1, 2, 4] {
        assert!(
            listing["samples"][i]["image_url"].is_null(),
            "sample index {i} has no servable file"
        );
    }
    let url = listing["samples"][0]["image_url"]
        .as_str()
        .unwrap()
        .to_string();

    let (status, headers, body) = send(&env.app, &url).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers[header::CONTENT_TYPE], "image/png");
    assert_eq!(headers[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
    assert_eq!(body, PNG);

    for n in 2..=5 {
        let uri = format!("/api/runs/{RUN_ID}/samples/RealFake140k/image/RealFake140k-{n}");
        let (status, _, _) = send(&env.app, &uri).await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "sample {n} must not be served"
        );
    }
}

#[tokio::test]
async fn missing_samples_dataset_or_sample_id_is_404() {
    let env = setup(&full_log());
    let (status, _) = get_json(&env.app, &format!("/api/runs/{RUN_ID}/samples/Nope")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    write_samples(&env.run_dir, json!([]));
    let (status, _, _) = send(
        &env.app,
        &format!("/api/runs/{RUN_ID}/samples/RealFake140k/image/missing"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}
