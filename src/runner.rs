use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tracing::debug;

use crate::aoc::Day;

/// How the harness will invoke a Solution.
#[derive(Debug)]
pub enum Runner {
    /// `sh -c <script>` — used for `--cmd`. The Part is `$1`.
    Shell(String),
    /// A program invoked with its arguments, then the Part.
    Program { program: PathBuf, args: Vec<String> },
}

#[derive(Debug)]
pub struct Outcome {
    pub stdout: String,
    pub stderr: String,
    pub success: bool,
    /// The process exit code, or `None` when it was killed by a signal.
    pub code: Option<i32>,
    pub elapsed: Duration,
}

/// Locate a Solution for a Day.
///
/// Contract: the program reads the Input on stdin, takes the Part number as its
/// first argument, writes the Answer on stdout, and sends diagnostics to stderr.
pub fn discover(solutions: &Path, day: Day, command: Option<&str>) -> Result<Runner> {
    if let Some(script) = command {
        return Ok(Runner::Shell(script.to_string()));
    }

    let dir = solutions
        .join(day.year.to_string())
        .join(format!("{:02}", day.day));
    if !dir.is_dir() {
        bail!(
            "no solution at {} — run `harness init {day}` first",
            dir.display()
        );
    }

    let python = dir.join("solve.py");
    if python.is_file() {
        return Ok(Runner::Program {
            program: PathBuf::from("python3"),
            args: vec![python.to_string_lossy().into_owned()],
        });
    }

    bail!(
        "no solve.py in {} — run `harness init {day}` or pass --cmd",
        dir.display()
    )
}

pub fn execute(runner: &Runner, part: u8, input: &str) -> Result<Outcome> {
    let mut command = match runner {
        Runner::Shell(script) => {
            let mut command = Command::new("sh");
            // `sh -c '<script>' harness <part>` makes the Part available as `$1`.
            command
                .arg("-c")
                .arg(script)
                .arg("harness")
                .arg(part.to_string());
            command
        }
        Runner::Program { program, args } => {
            let mut command = Command::new(program);
            command.args(args);
            command.arg(part.to_string());
            if program == Path::new("python3") {
                // Python block-buffers stdout when it is a pipe, which would
                // hide output until the process exits. `--cmd` is left alone.
                command.env("PYTHONUNBUFFERED", "1");
            }
            command
        }
    };

    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    debug!(?runner, part, input_bytes = input.len(), "running solution");
    let started = Instant::now();
    let mut child = command
        .spawn()
        .with_context(|| format!("spawning {runner:?}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        // A solver is allowed to exit without draining stdin; that is not an
        // error we care about, the answer on stdout is what matters.
        let _ = stdin.write_all(input.as_bytes());
    }

    let stdout = child
        .stdout
        .take()
        .context("capturing the solution's stdout")?;
    let stderr = child
        .stderr
        .take()
        .context("capturing the solution's stderr")?;
    let out_thread = thread::spawn(move || copy_live(stdout, true));
    let err_thread = thread::spawn(move || copy_live(stderr, false));
    let status = child
        .wait()
        .with_context(|| format!("running {runner:?}"))?;
    let stdout = out_thread.join().unwrap_or_default();
    let stderr = err_thread.join().unwrap_or_default();
    let elapsed = started.elapsed();
    debug!(
        success = status.success(),
        millis = elapsed.as_millis() as u64,
        stdout_bytes = stdout.len(),
        stderr_bytes = stderr.len(),
        "solution finished"
    );

    Ok(Outcome {
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
        success: status.success(),
        code: status.code(),
        elapsed,
    })
}

/// Copy a child stream to the terminal while keeping the bytes for the Answer.
fn copy_live<R: Read>(mut reader: R, to_stdout: bool) -> Vec<u8> {
    let mut all = Vec::new();
    let mut buffer = [0u8; 8 * 1024];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => {
                all.extend_from_slice(&buffer[..n]);
                if to_stdout {
                    let mut out = std::io::stdout().lock();
                    let _ = out.write_all(&buffer[..n]);
                    let _ = out.flush();
                } else {
                    let mut err = std::io::stderr().lock();
                    let _ = err.write_all(&buffer[..n]);
                    let _ = err.flush();
                }
            }
            Err(_) => break,
        }
    }
    all
}
