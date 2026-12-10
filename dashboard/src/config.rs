use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug, Clone)]
#[command(
    name = "dashboard",
    about = "DeepfakeBench training and results dashboard"
)]
pub struct Config {
    /// Directory scanned (up to 3 levels deep) for runs containing metrics.jsonl.
    #[arg(long, default_value = "./logs")]
    pub runs_dir: PathBuf,

    /// Directory with the static frontend.
    #[arg(long, default_value = "dashboard/web")]
    pub web_dir: PathBuf,

    /// Address to bind. Keep it on loopback unless you really mean to expose the dashboard.
    #[arg(long, default_value = "127.0.0.1")]
    pub bind: String,

    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Extra directory sample images may be served from (repeatable).
    /// The working directory and each run directory are always allowed.
    /// The trainer records image paths relative to its `rgb_dir`, hence the default.
    #[arg(long = "data-root", default_value = "datasets/rgb")]
    pub data_roots: Vec<PathBuf>,

    /// Base URL of the Python inference sidecar (dashboard/sidecar/server.py).
    #[arg(long, default_value = "http://127.0.0.1:8765")]
    pub sidecar_url: String,

    /// Do not start the sidecar with the dashboard (by default it is started when it is not running).
    #[arg(long)]
    pub no_sidecar: bool,

    /// Python used to start the sidecar.
    #[arg(long, default_value = ".venv/Scripts/python.exe")]
    pub python: PathBuf,

    /// A run without a run_end event counts as live while its log changed this recently.
    /// Generous on purpose: the trainer writes nothing while it evaluates.
    #[arg(long, default_value_t = 600)]
    pub live_window_secs: u64,
}

impl Config {
    pub fn for_tests(runs_dir: PathBuf, web_dir: PathBuf) -> Self {
        Self {
            runs_dir,
            web_dir,
            bind: "127.0.0.1".into(),
            port: 0,
            data_roots: Vec::new(),
            sidecar_url: "http://127.0.0.1:1".into(),
            no_sidecar: true,
            python: PathBuf::from("python"),
            live_window_secs: 30,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_images_are_looked_up_in_the_repo_dataset_folder_by_default() {
        let cfg = Config::parse_from(["dashboard"]);
        assert_eq!(cfg.data_roots, vec![PathBuf::from("datasets/rgb")]);
    }
}
