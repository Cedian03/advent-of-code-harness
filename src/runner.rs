use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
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

    let output = child
        .wait_with_output()
        .with_context(|| format!("running {runner:?}"))?;
    let elapsed = started.elapsed();
    debug!(
        success = output.status.success(),
        millis = elapsed.as_millis() as u64,
        stdout_bytes = output.stdout.len(),
        stderr_bytes = output.stderr.len(),
        "solution finished"
    );

    Ok(Outcome {
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        success: output.status.success(),
        code: output.status.code(),
        elapsed,
    })
}
