//! Talks to `python -m sqa gui-bridge` (sqa/gui_bridge.py) over JSON lines.
//!
//! The bridge process holds the loaded recording and the last audit result,
//! so there is exactly one of it and requests are serialised through a mutex.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use serde_json::{Value, json};

struct Process {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Clone, Default)]
pub struct Bridge {
    process: Arc<Mutex<Option<Process>>>,
    next_id: Arc<AtomicU64>,
    /// FIFO turn-taking so requests reach the bridge in the order the UI made them.
    queue: Arc<tokio::sync::Mutex<()>>,
}

impl std::fmt::Debug for Bridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Bridge")
    }
}

/// Launch commands, tried in order until one answers: `$SQA_PYTHON -m sqa`,
/// an installed `sqa` script, then `python -m sqa` (with the repository on
/// PYTHONPATH so an un-installed checkout works too).
pub fn candidates(sqa_python: Option<String>) -> Vec<(String, Vec<String>)> {
    let module = vec!["-m".to_string(), "sqa".to_string()];
    let mut list = Vec::new();
    if let Some(python) = sqa_python.filter(|p| !p.trim().is_empty()) {
        list.push((python, module.clone()));
    }
    list.push(("sqa".to_string(), vec![]));
    let pythons: &[&str] = if cfg!(windows) { &["python", "py"] } else { &["python3", "python"] };
    list.extend(pythons.iter().map(|p| ((*p).to_string(), module.clone())));
    list
}

fn repo_dir() -> Option<PathBuf> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent()?.to_path_buf();
    dir.join("sqa").is_dir().then_some(dir)
}

fn spawn(program: &str, prefix: &[String]) -> std::io::Result<Child> {
    let mut command = Command::new(program);
    command.args(prefix).arg("gui-bridge");
    if let Some(dir) = repo_dir() {
        let mut paths = vec![dir];
        if let Some(existing) = std::env::var_os("PYTHONPATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            command.env("PYTHONPATH", joined);
        }
    }
    command
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command.spawn()
}

/// What the process wrote to stderr before it died, for the error message.
fn exit_message(child: &mut Child) -> String {
    if matches!(child.try_wait(), Ok(None)) {
        let _ = child.kill();
    }
    let _ = child.wait();
    let mut stderr = String::new();
    if let Some(mut pipe) = child.stderr.take() {
        let _ = pipe.read_to_string(&mut stderr);
    }
    let lines: Vec<&str> = stderr.lines().collect();
    let tail = lines[lines.len().saturating_sub(4)..].join("\n");
    if tail.is_empty() { "exited unexpectedly".into() } else { tail }
}

fn exchange(process: &mut Process, request: &Value) -> Result<Option<Value>, String> {
    writeln!(process.stdin, "{request}")
        .and_then(|()| process.stdin.flush())
        .map_err(|e| e.to_string())?;
    let mut line = String::new();
    if process.stdout.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
        return Ok(None);
    }
    serde_json::from_str(&line).map(Some).map_err(|e| format!("invalid bridge response: {e}"))
}

/// Starts the first candidate that answers an `init` handshake.
fn start() -> Result<Process, String> {
    let mut errors = Vec::new();
    for (program, prefix) in candidates(std::env::var("SQA_PYTHON").ok()) {
        let mut child = match spawn(&program, &prefix) {
            Ok(child) => child,
            Err(e) => {
                errors.push(format!("{program}: {e}"));
                continue;
            }
        };
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            errors.push(format!("{program}: no pipes"));
            continue;
        };
        let mut process = Process { child, stdin, stdout: BufReader::new(stdout) };
        match exchange(&mut process, &json!({"id": 0, "op": "init"})) {
            Ok(Some(response)) if response["ok"].as_bool() == Some(true) => return Ok(process),
            _ => {
                let message = exit_message(&mut process.child);
                errors.push(format!("{program}: {message}"));
            }
        }
    }
    Err(format!(
        "Could not start the sqa bridge. Install the package (pip install -e .) or set SQA_PYTHON to a \
         Python that has numpy, scipy and pandas.\n{}",
        errors.join("\n")
    ))
}

pub fn unwrap_response(response: &Value) -> Result<Value, String> {
    if response["ok"].as_bool() == Some(true) {
        Ok(response["result"].clone())
    } else {
        Err(response["error"].as_str().unwrap_or("unknown bridge error").to_string())
    }
}

impl Bridge {
    /// Blocking call; run it off the UI thread.
    pub fn call(&self, op: &str, args: Value) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let request = json!({"id": id, "op": op, "args": args});
        let mut slot = self.process.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(start()?);
        }
        let Some(process) = slot.as_mut() else {
            return Err("bridge not running".into());
        };
        match exchange(process, &request) {
            Ok(Some(response)) => unwrap_response(&response),
            Ok(None) | Err(_) => {
                // The recording lived in that process, so don't silently
                // restart: the next call starts a fresh bridge.
                let message = slot.take().map_or_else(String::new, |mut p| exit_message(&mut p.child));
                Err(format!("the sqa bridge stopped ({message}); load the recording again"))
            }
        }
    }

    /// Runs requests in order, back to back, without other requests in between
    /// (e.g. load then audit). Stops at the first error.
    pub async fn run(self, requests: Vec<(&'static str, Value)>) -> Result<Vec<Value>, String> {
        let queue = Arc::clone(&self.queue);
        let _turn = queue.lock().await;
        tokio::task::spawn_blocking(move || {
            requests.into_iter().map(|(op, args)| self.call(op, args)).collect()
        })
        .await
        .map_err(|e| e.to_string())?
    }

    pub async fn request(self, op: &'static str, args: Value) -> Result<Value, String> {
        let mut values = self.run(vec![(op, args)]).await?;
        values.pop().ok_or_else(|| "no response".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwrap_response_maps_ok_and_error() {
        assert_eq!(unwrap_response(&json!({"ok": true, "result": {"x": 1}})), Ok(json!({"x": 1})));
        assert_eq!(unwrap_response(&json!({"ok": false, "error": "boom"})), Err("boom".to_string()));
        assert!(unwrap_response(&json!({})).is_err());
    }

    #[test]
    fn candidates_prefer_the_configured_python() {
        let list = candidates(Some("C:/venv/python.exe".into()));
        assert_eq!(list[0], ("C:/venv/python.exe".to_string(), vec!["-m".to_string(), "sqa".to_string()]));
        assert_eq!(list[1].0, "sqa");
        assert_eq!(candidates(Some(" ".into()))[0].0, "sqa");
    }

    #[test]
    fn repo_dir_points_at_the_python_package() {
        assert!(repo_dir().is_some_and(|d| d.join("sqa").join("gui_bridge.py").is_file()));
    }
}
