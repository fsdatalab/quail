//! The driver of `tests/helpers/query_server.py`, one process per thread.

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use serde::Deserialize;

const SECONDS_PER_QUERY: u64 = 120;

/// The rows of one run, or the error it raised.
#[derive(Debug, Deserialize)]
pub struct Outcome {
    pub rows: Option<Vec<String>>,
    pub error: Option<String>,
}

/// One query run on plain DataFusion and on Quail with its rewrites off and on.
#[derive(Debug, Deserialize)]
pub struct Answer {
    pub ai_sql: String,
    pub plain: Outcome,
    pub unoptimized: Outcome,
    pub optimized: Outcome,
}

struct Server {
    child: Child,
    requests: ChildStdin,
    replies: Receiver<String>,
}

impl Server {
    fn start() -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut child = Command::new("uv")
            .args([
                "run",
                "--no-sync",
                "python",
                "tests/helpers/query_server.py",
            ])
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("uv starts the query server");
        let requests = child.stdin.take().expect("the server's input");
        let output = child.stdout.take().expect("the server's output");
        let (sender, replies) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines() {
                let Ok(line) = line else { break };
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            requests,
            replies,
        }
    }

    fn ask(&mut self, seed: u8, sql: &str) -> Result<Answer, String> {
        let request = serde_json::json!({"seed": seed, "sql": sql});
        writeln!(self.requests, "{request}").map_err(|error| error.to_string())?;
        let reply = self
            .replies
            .recv_timeout(Duration::from_secs(SECONDS_PER_QUERY))
            .map_err(|error| format!("the query server gave no answer: {error}"))?;
        serde_json::from_str(&reply).map_err(|error| error.to_string())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

thread_local! {
    static SERVER: RefCell<Option<Server>> = const { RefCell::new(None) };
}

/// Runs the query over `tables(seed)`.
///
/// # Errors
/// When the server dies or gives no answer in time. The next call starts
/// a new server.
pub fn ask(seed: u8, sql: &str) -> Result<Answer, String> {
    SERVER.with_borrow_mut(|server| {
        let answer = server.get_or_insert_with(Server::start).ask(seed, sql);
        if answer.is_err() {
            *server = None;
        }
        answer
    })
}
