use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};

use harness::address::{self, Address};
use harness::aoc::{self, Day, TestCase, answer_from_stdout, input_path, load_examples};
use harness::archive::{self, load_puzzle};
use harness::extract;
use harness::remote::{self, SubmitStatus};
use harness::runner::{self, Runner};

const ARCHIVE: &str = ".aoc";
const SOLUTIONS: &str = "solutions";

#[derive(Parser)]
#[command(
    name = "harness",
    version,
    about = "Advent of Code support harness: fetch a Day, scaffold solve.py, run the examples and input, submit an answer"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Fetch a Day, extract examples, import input, scaffold solve.py
    Init(InitArgs),
    /// Run solve.py on the examples and the real input
    Run(RunArgs),
    /// Post an answer to adventofcode.com
    Submit(SubmitArgs),
}

#[derive(Args)]
struct InitArgs {
    /// Day to prepare, e.g. 2025/2
    #[arg(value_parser = address::parse_day)]
    day: Day,

    /// Import a puzzle input from a file instead of fetching it
    #[arg(long)]
    input: Option<PathBuf>,

    /// Refetch the statement (use after Part One is accepted to pull Part Two)
    #[arg(long)]
    refresh: bool,

    /// Replace solve.py and the generated example cases
    #[arg(long)]
    force: bool,
}

/// The OpenCode default can be a tool-call-only model, which never returns
/// final text. Use a text model unless the user asked for another one.
const DEFAULT_EXTRACT_MODEL: &str = "opencode/deepseek-v4.1-flash-free";

#[derive(Args)]
struct RunArgs {
    /// Day to run, optionally one Part: 2025/2 or 2025/2-1
    #[arg(value_parser = address::parse_address)]
    target: Address,

    /// Override the solution command (sh -c; input on stdin, Part as $1)
    #[arg(long)]
    cmd: Option<String>,
}

#[derive(Args)]
struct SubmitArgs {
    /// Day and Part to submit, e.g. 2025/2-1
    #[arg(value_parser = address::parse_part_address)]
    target: Address,

    /// The answer; omit to run solve.py and submit its output
    answer: Option<String>,

    /// Override the solution command used when no answer is given
    #[arg(long)]
    cmd: Option<String>,
}

/// A usage or precondition error: the invocation is impossible, so exit 2.
#[derive(Debug)]
struct UsageError(String);

impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UsageError {}

fn usage(message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(UsageError(message.into()))
}

fn main() {
    silence_sigpipe();
    let cli = Cli::parse();
    init_logging();
    match dotenvy::dotenv() {
        Ok(path) => tracing::debug!(path = %path.display(), "loaded .env"),
        Err(err) if err.not_found() => tracing::debug!("no .env file found"),
        Err(err) => tracing::warn!(%err, "could not load .env"),
    }
    if let Err(err) = run_cli(cli) {
        if err.downcast_ref::<UsageError>().is_some() {
            eprintln!("error: {err}");
            std::process::exit(2);
        }
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

fn run_cli(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Init(args) => init_command(args),
        Command::Run(args) => run_command(args),
        Command::Submit(args) => submit_command(args),
    }
}

fn init_logging() {
    use tracing_subscriber::EnvFilter;

    let filter = EnvFilter::try_from_env("HARNESS_LOG")
        .or_else(|_| EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| EnvFilter::new("warn"));

    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_writer(std::io::stderr)
        .try_init();
}

fn init_command(args: InitArgs) -> Result<()> {
    let day = args.day;
    if !aoc::is_released(day.year, day.day) {
        return Err(usage(format!(
            "{day} has not been released (unlocks {})",
            aoc::release_label(day.year, day.day)
        )));
    }

    let archive = Path::new(ARCHIVE);
    let cookie = remote::session_cookie();
    if cookie.is_none() && (args.refresh || !input_path(archive, day).is_file()) {
        eprintln!(
            "note: no AOC_SESSION; Input and Part Two are unavailable (import an Input with --input FILE)"
        );
    }

    let puzzle = archive::fetch_day(archive, day, cookie, args.refresh)?;

    if let Some(input) = &args.input {
        let bytes = fs::read(input).with_context(|| format!("reading {}", input.display()))?;
        if bytes.is_empty() {
            return Err(usage("input is empty; nothing imported"));
        }
        let path = archive::write_input(archive, day, &bytes)?;
        println!("imported input -> {}", path.display());
    }

    let dir = solution_dir(day);
    fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let source = dir.join("solve.py");
    if args.force || !source.is_file() {
        fs::write(&source, PYTHON_TEMPLATE)
            .with_context(|| format!("writing {}", source.display()))?;
        println!("created {}", source.display());
    } else {
        println!("solution already exists at {}", source.display());
    }

    let parts: Vec<u8> = puzzle.parts.iter().map(|part| part.number).collect();
    let examples_dir = dir.join("examples");
    let missing: Vec<u8> = parts
        .iter()
        .copied()
        .filter(|part| !examples_dir.join(format!("part{part}")).is_dir())
        .collect();

    if args.force || !missing.is_empty() {
        let statement_path = archive::puzzle_dir(archive, day).join("puzzle.md");
        let statement = fs::read_to_string(&statement_path).unwrap_or_default();
        if let Some(tests) = extract_examples(day, &statement, &statement_path, args.force) {
            let written = write_examples(&dir, &parts, &tests, args.force, &missing)?;
            println!("examples: {written} case(s) in {}", examples_dir.display());
        } else {
            println!("examples: extraction unavailable; existing cases left as-is");
        }
    } else {
        println!("examples: already present in {}", examples_dir.display());
    }

    println!(
        "puzzle: {}",
        archive::puzzle_dir(archive, day)
            .join("puzzle.md")
            .display()
    );
    let input = input_path(archive, day);
    if input.is_file() {
        println!("input: {}", input.display());
    } else {
        println!("input: missing — run `harness init {day} --input FILE`");
    }

    println!();
    println!("next: harness run {day}");
    Ok(())
}

fn extract_examples(
    day: Day,
    statement: &str,
    statement_path: &Path,
    force: bool,
) -> Option<Vec<TestCase>> {
    if statement.trim().is_empty() {
        return None;
    }
    if !force && let Some(cached) = extract::cached_examples(Path::new(ARCHIVE), day, statement) {
        println!("using cached examples");
        return Some(cached);
    }

    let model = std::env::var("HARNESS_EXTRACT_MODEL")
        .ok()
        .filter(|model| !model.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_EXTRACT_MODEL.to_string());
    println!("extracting examples with opencode ({model})...");
    let opencode = std::env::var("HARNESS_OPENCODE_BIN").unwrap_or_else(|_| "opencode".to_string());
    match extract::examples_with_opencode(Path::new(&opencode), statement_path, Some(&model)) {
        Ok(tests) => {
            if let Err(err) = extract::cache_examples(Path::new(ARCHIVE), day, statement, &tests) {
                eprintln!("warning: could not cache examples: {err:#}");
            }
            Some(tests)
        }
        Err(err) => {
            eprintln!("warning: opencode extraction failed ({err:#})");
            None
        }
    }
}

/// Materialize Examples into `examples/part<N>/<NN>/`. An existing Part
/// directory is never rewritten; `--force` replaces the whole tree. Parts that
/// extraction found nothing for still get an empty directory, so a settled Part
/// is not extracted again.
fn write_examples(
    dir: &Path,
    parts: &[u8],
    tests: &[TestCase],
    force: bool,
    missing: &[u8],
) -> Result<usize> {
    let examples = dir.join("examples");
    if force && examples.exists() {
        fs::remove_dir_all(&examples)
            .with_context(|| format!("replacing {}", examples.display()))?;
    }

    let targets: Vec<u8> = if force {
        parts.to_vec()
    } else {
        missing.to_vec()
    };

    let mut written = 0;
    for part in targets {
        let part_dir = examples.join(format!("part{part}"));
        if part_dir.exists() {
            continue;
        }
        fs::create_dir_all(&part_dir)
            .with_context(|| format!("creating {}", part_dir.display()))?;

        let mut index = 0;
        for test in tests.iter().filter(|test| test.part == part) {
            index += 1;
            let case = part_dir.join(format!("{index:02}"));
            fs::create_dir_all(&case).with_context(|| format!("creating {}", case.display()))?;
            let input = case.join("input.txt");
            fs::write(&input, &test.input)
                .with_context(|| format!("writing {}", input.display()))?;
            let expected = case.join("expected.txt");
            fs::write(&expected, format!("{}\n", test.expected.trim()))
                .with_context(|| format!("writing {}", expected.display()))?;
            written += 1;
        }
    }
    Ok(written)
}

fn run_command(args: RunArgs) -> Result<()> {
    let day = args.target.day;
    let archive = Path::new(ARCHIVE);
    let puzzle = load_puzzle(archive, day).ok();
    let parts: Vec<u8> = match args.target.part {
        Some(part) => vec![part],
        None => puzzle
            .as_ref()
            .map(|puzzle| puzzle.parts.iter().map(|part| part.number).collect())
            .unwrap_or_else(|| vec![1]),
    };

    let solution = runner::discover(Path::new(SOLUTIONS), day, args.cmd.as_deref())?;
    let tests: Vec<TestCase> = load_examples(&solution_dir(day))?
        .into_iter()
        .filter(|test| parts.contains(&test.part))
        .collect();
    let input = fs::read_to_string(input_path(archive, day)).ok();

    match &puzzle {
        Some(puzzle) => println!("{day} — {}", puzzle.title),
        None => println!("{day}"),
    }

    let mut failures = 0usize;
    for part in &parts {
        println!();
        println!("part {part}");

        let mut ran_any = false;
        for (index, test) in tests.iter().filter(|test| test.part == *part).enumerate() {
            ran_any = true;
            run_example(&solution, *part, index + 1, test, &mut failures)?;
        }
        if let Some(input) = &input {
            ran_any = true;
            run_input(&solution, *part, input, &mut failures)?;
        }
        if !ran_any {
            println!("  (no examples or input)");
        }
    }

    if input.is_none() {
        println!();
        println!("no input imported; run `harness init {day} --input FILE`");
    }

    if failures > 0 {
        println!();
        println!("{failures} case(s) failed");
        std::process::exit(1);
    }
    Ok(())
}

fn run_example(
    solution: &Runner,
    part: u8,
    index: usize,
    test: &TestCase,
    failures: &mut usize,
) -> Result<()> {
    let outcome = runner::execute(solution, part, &test.input)?;
    let actual = answer_from_stdout(&outcome.stdout)
        .unwrap_or("")
        .to_string();
    let expected = test.expected.trim();
    let passed = outcome.success && actual == expected;

    println!(
        "  example {index:02}  {}  {}ms",
        if passed { "PASS" } else { "FAIL" },
        outcome.elapsed.as_millis()
    );
    print_input(&test.input);
    println!("    expected: {expected}");

    if !passed {
        *failures += 1;
        if !outcome.success {
            println!("    exit:     {}", exit_label(outcome.code));
        }
        println!(
            "    actual:   {}",
            if actual.is_empty() {
                "<no output>"
            } else {
                &actual
            }
        );
        if !outcome.stdout.trim().is_empty() && outcome.stdout.trim() != actual {
            print_block("stdout", outcome.stdout.trim());
        }
        if !outcome.stderr.trim().is_empty() {
            print_block("stderr", outcome.stderr.trim());
        }
    }
    Ok(())
}

fn run_input(solution: &Runner, part: u8, input: &str, failures: &mut usize) -> Result<()> {
    let outcome = runner::execute(solution, part, input)?;
    let answer = answer_from_stdout(&outcome.stdout).unwrap_or("");
    let millis = outcome.elapsed.as_millis();

    if outcome.success {
        println!(
            "  input       PASS  answer={}  {millis}ms",
            if answer.is_empty() {
                "<no output>"
            } else {
                answer
            }
        );
    } else {
        *failures += 1;
        println!(
            "  input       FAIL  exit {}  {millis}ms",
            exit_label(outcome.code)
        );
        if !outcome.stdout.trim().is_empty() {
            print_block("stdout", outcome.stdout.trim());
        }
        if !outcome.stderr.trim().is_empty() {
            print_block("stderr", outcome.stderr.trim());
        }
    }
    Ok(())
}

fn exit_label(code: Option<i32>) -> String {
    code.map_or_else(|| "signal".to_string(), |code| code.to_string())
}

fn print_input(input: &str) {
    println!("    input:");
    if input.is_empty() {
        println!("      ");
        return;
    }
    for line in input.lines() {
        println!("      {line}");
    }
}

fn print_block(label: &str, text: &str) {
    println!("    {label}:");
    for line in text.lines() {
        println!("      {line}");
    }
}

fn submit_command(args: SubmitArgs) -> Result<()> {
    let day = args.target.day;
    let part = args
        .target
        .part
        .ok_or_else(|| usage("submit needs a Part, e.g. 2025/2-1"))?;
    let archive = Path::new(ARCHIVE);

    if remote::session_cookie().is_none() {
        return Err(usage(
            "submit needs AOC_SESSION; set it in .env or the environment",
        ));
    }

    let answer = match args.answer {
        Some(answer) => answer,
        None => {
            let input = fs::read_to_string(input_path(archive, day)).with_context(|| {
                format!("no input for {day}; run `harness init {day} --input FILE`")
            })?;
            let solution = runner::discover(Path::new(SOLUTIONS), day, args.cmd.as_deref())?;
            let outcome = runner::execute(&solution, part, &input)?;
            if !outcome.success {
                for line in outcome.stderr.trim().lines().take(10) {
                    eprintln!("  {line}");
                }
                bail!("the solution failed; no answer to submit");
            }
            answer_from_stdout(&outcome.stdout)
                .unwrap_or("")
                .to_string()
        }
    };

    if answer.trim().is_empty() {
        return Err(usage(
            "no answer: pass one as an argument or make solve.py print it",
        ));
    }

    let report = remote::submit(day, part, &answer)?;
    println!(
        "part {part}: {} — {}",
        report.status.as_str(),
        report.message
    );

    if report.status == SubmitStatus::Accepted && part == 1 {
        let has_part_two = load_puzzle(archive, day)
            .map(|puzzle| puzzle.is_complete())
            .unwrap_or(false);
        if !has_part_two {
            println!("run `harness init {day} --refresh` to pull Part Two");
        }
    }

    if report.status != SubmitStatus::Accepted {
        std::process::exit(1);
    }
    Ok(())
}

fn solution_dir(day: Day) -> PathBuf {
    Path::new(SOLUTIONS)
        .join(day.year.to_string())
        .join(format!("{:02}", day.day))
}

/// Rust ignores SIGPIPE, which turns `harness | head` into a panic on a closed
/// stdout. Restore the usual Unix behavior of exiting quietly.
#[cfg(unix)]
fn silence_sigpipe() {
    // SAFETY: setting a signal disposition to the default is always valid.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

#[cfg(not(unix))]
fn silence_sigpipe() {}

const PYTHON_TEMPLATE: &str = r#"#!/usr/bin/env python3
import sys


def part1(data: str) -> str:
    raise NotImplementedError


def part2(data: str) -> str:
    raise NotImplementedError


def main() -> None:
    part = int(sys.argv[1])
    data = sys.stdin.read()
    answer = part1(data) if part == 1 else part2(data)
    print(answer)


if __name__ == "__main__":
    main()
"#;
