//! Incremental reader for an append-only JSONL file.
//! Only newline-terminated lines are returned, so a half-written line is held back
//! until the writer finishes it.

use std::io::SeekFrom;
use std::path::PathBuf;
use tokio::io::{AsyncReadExt, AsyncSeekExt};

pub struct Tailer {
    path: PathBuf,
    offset: u64,
    partial: Vec<u8>,
}

impl Tailer {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            offset: 0,
            partial: Vec::new(),
        }
    }

    /// Complete lines appended since the last call. A shrunken file (rotated or
    /// truncated) restarts from the beginning.
    pub async fn poll(&mut self) -> std::io::Result<Vec<String>> {
        let len = tokio::fs::metadata(&self.path).await?.len();
        if len < self.offset {
            self.offset = 0;
            self.partial.clear();
        }
        if len == self.offset {
            return Ok(Vec::new());
        }
        let mut file = tokio::fs::File::open(&self.path).await?;
        file.seek(SeekFrom::Start(self.offset)).await?;
        let mut chunk = Vec::with_capacity((len - self.offset) as usize);
        file.take(len - self.offset).read_to_end(&mut chunk).await?;
        self.offset += chunk.len() as u64;
        Ok(self.split(chunk))
    }

    fn split(&mut self, chunk: Vec<u8>) -> Vec<String> {
        self.partial.extend_from_slice(&chunk);
        let Some(last_newline) = self.partial.iter().rposition(|b| *b == b'\n') else {
            return Vec::new();
        };
        let remainder = self.partial.split_off(last_newline + 1);
        let complete = std::mem::replace(&mut self.partial, remainder);
        complete
            .split(|b| *b == b'\n')
            .map(|raw| String::from_utf8_lossy(raw).trim().to_string())
            .filter(|line| !line.is_empty())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn append(path: &std::path::Path, data: &str) {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        f.write_all(data.as_bytes()).unwrap();
    }

    #[tokio::test]
    async fn holds_back_partial_line_until_newline() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.jsonl");
        append(&path, "{\"a\":1}\n{\"b\":");
        let mut tail = Tailer::new(path.clone());
        assert_eq!(tail.poll().await.unwrap(), vec![r#"{"a":1}"#]);
        assert!(tail.poll().await.unwrap().is_empty());
        append(&path, "2}\n");
        assert_eq!(tail.poll().await.unwrap(), vec![r#"{"b":2}"#]);
    }

    #[tokio::test]
    async fn handles_crlf_blank_lines_and_empty_polls() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.jsonl");
        append(&path, "{\"a\":1}\r\n\n  \n{\"a\":2}\n");
        let mut tail = Tailer::new(path.clone());
        assert_eq!(tail.poll().await.unwrap(), vec![r#"{"a":1}"#, r#"{"a":2}"#]);
        assert!(tail.poll().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn restarts_after_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.jsonl");
        append(&path, "{\"a\":1}\n{\"a\":2}\n");
        let mut tail = Tailer::new(path.clone());
        assert_eq!(tail.poll().await.unwrap().len(), 2);
        std::fs::write(&path, "{\"a\":3}\n").unwrap();
        assert_eq!(tail.poll().await.unwrap(), vec![r#"{"a":3}"#]);
    }

    #[tokio::test]
    async fn missing_file_is_an_error_not_a_panic() {
        let dir = tempfile::tempdir().unwrap();
        let mut tail = Tailer::new(dir.path().join("nope.jsonl"));
        assert!(tail.poll().await.is_err());
    }
}
