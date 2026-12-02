use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use aoc_archive::model::Puzzle;
use aoc_archive::remote::RemoteDayState;
use aoc_archive::scrape;
use serde::{Deserialize, Serialize};
use tracing::warn;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TaskId {
    pub year: u32,
    pub day: u32,
}

impl TaskId {
    pub fn new(year: u32, day: u32) -> Self {
        Self { year, day }
    }
}

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{:02}", self.year, self.day)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestCase {
    pub part: u8,
    pub input: String,
    pub expected: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SubmitStatus {
    Accepted,
    Rejected,
    TooSoon { wait_seconds: Option<u64> },
    WrongLevel,
    Unknown,
}

impl SubmitStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
            Self::TooSoon { .. } => "too_soon",
            Self::WrongLevel => "wrong_level",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SubmitReport {
    pub status: SubmitStatus,
    pub verdict: Verdict,
    pub message: String,
    /// Set when submitting Part One revealed Part Two.
    pub part2_unlocked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Matches an answer AoC recorded for this account.
    Correct,
    /// Contradicts a known answer.
    Incorrect,
    /// No oracle: the answer was recorded but not checked.
    Unverified,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Correct => "correct",
            Self::Incorrect => "incorrect",
            Self::Unverified => "unverified",
        }
    }
}

/// One logged Submit: the Answer, the site's status, and the time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Submission {
    /// Unix seconds.
    pub at: u64,
    pub part: u8,
    pub answer: String,
    /// `accepted`, `rejected`, `too_soon`, `wrong_level`, or `unknown`.
    pub status: String,
    /// `correct`, `incorrect`, `unverified`, or absent.
    pub verdict: Option<String>,
    pub message: String,
    pub wait_seconds: Option<u64>,
}

pub fn tests_from_puzzle(puzzle: &Puzzle) -> Vec<TestCase> {
    puzzle
        .parts
        .iter()
        .flat_map(|part| {
            part.examples.iter().filter_map(|example| {
                example.expected.as_ref().map(|expected| TestCase {
                    part: part.number,
                    input: example.input.clone(),
                    expected: expected.clone(),
                })
            })
        })
        .collect()
}

/// Load the runnable examples scaffolded next to a solution:
/// `examples/part<N>/<NN>/{input.txt,expected.txt}`. Case directories are read
/// in lexical order, Part One before Part Two.
pub fn load_examples(solution_dir: &Path) -> Result<Vec<TestCase>> {
    use std::path::Path;

    fn case_dirs(dir: &Path) -> Result<Vec<PathBuf>> {
        let mut dirs = Vec::new();
        if !dir.is_dir() {
            return Ok(dirs);
        }
        for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
            let path = entry?.path();
            if path.is_dir() {
                dirs.push(path);
            }
        }
        dirs.sort();
        Ok(dirs)
    }

    let examples = solution_dir.join("examples");
    let mut tests = Vec::new();
    for part in 1u8..=2 {
        for case in case_dirs(&examples.join(format!("part{part}")))? {
            let input_path = case.join("input.txt");
            let expected_path = case.join("expected.txt");
            if !input_path.is_file() || !expected_path.is_file() {
                continue;
            }
            let input = fs::read_to_string(&input_path)
                .with_context(|| format!("reading {}", input_path.display()))?;
            let expected = fs::read_to_string(&expected_path)
                .with_context(|| format!("reading {}", expected_path.display()))?;
            let expected = expected.trim();
            if expected.is_empty() {
                continue;
            }
            tests.push(TestCase {
                part,
                input,
                expected: expected.to_string(),
            });
        }
    }
    Ok(tests)
}

pub fn input_path(archive: &Path, id: TaskId) -> PathBuf {
    scrape::puzzle_dir(archive, id.year, id.day).join("input.txt")
}

/// The Answer is the last non-empty line of stdout; everything before it is
/// diagnostic output. One extractor keeps examples and real runs in agreement.
pub fn answer_from_stdout(stdout: &str) -> Option<&str> {
    stdout
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
}

fn answers_path(archive: &Path, id: TaskId) -> PathBuf {
    scrape::puzzle_dir(archive, id.year, id.day).join("answers.json")
}

/// Store a Part's Answer in `answers.json`. Writing is unconditional: callers
/// only reach here after the answer is known good (for example, accepted by the
/// site).
pub fn write_answer(archive: &Path, id: TaskId, part: u8, answer: &str) -> Result<()> {
    let path = answers_path(archive, id);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let mut answers: BTreeMap<String, String> = fs::read_to_string(&path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default();
    answers.insert(part.to_string(), answer.trim().to_string());
    fs::write(&path, serde_json::to_string_pretty(&answers)?)
        .with_context(|| format!("writing {}", path.display()))
}

pub fn submission_log_path(archive: &Path, id: TaskId) -> PathBuf {
    scrape::puzzle_dir(archive, id.year, id.day).join("submissions.jsonl")
}

/// Read the append-only Submission log, skipping malformed lines.
pub fn read_submissions(archive: &Path, id: TaskId) -> Vec<Submission> {
    let path = submission_log_path(archive, id);
    let Ok(text) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    let mut submissions = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Submission>(line) {
            Ok(submission) => submissions.push(submission),
            Err(err) => warn!(
                path = %path.display(),
                line = index + 1,
                %err,
                "skipping malformed submission log line"
            ),
        }
    }
    submissions
}

pub fn append_submission(archive: &Path, id: TaskId, submission: &Submission) -> Result<()> {
    let path = submission_log_path(archive, id);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("opening {}", path.display()))?;
    writeln!(file, "{}", serde_json::to_string(submission)?)
        .with_context(|| format!("writing {}", path.display()))
}

/// Whether the site already refused this exact Answer for this Part.
pub fn is_rejected(archive: &Path, id: TaskId, part: u8, answer: &str) -> bool {
    let answer = answer.trim();
    read_submissions(archive, id).iter().any(|entry| {
        entry.part == part && entry.status == "rejected" && entry.answer.trim() == answer
    })
}

/// Remove a refused Answer from `answers.json`; a stored answer the site
/// rejected must not remain a local oracle.
pub fn remove_recorded_answer(archive: &Path, id: TaskId, part: u8, answer: &str) -> Result<()> {
    let path = answers_path(archive, id);
    let Ok(text) = fs::read_to_string(&path) else {
        return Ok(());
    };
    let mut answers: BTreeMap<String, String> = serde_json::from_str(&text).unwrap_or_default();
    let key = part.to_string();
    let matches = answers
        .get(&key)
        .is_some_and(|stored| stored.trim() == answer.trim());
    if !matches {
        return Ok(());
    }
    answers.remove(&key);
    fs::write(&path, serde_json::to_string_pretty(&answers)?)
        .with_context(|| format!("writing {}", path.display()))
}

/// The one Part a Submit can be accepted for.
pub fn open_part(state: &RemoteDayState) -> Option<u8> {
    if !state.part1.solved {
        Some(1)
    } else if !state.part2.solved {
        Some(2)
    } else {
        None
    }
}

/// Whether a requested Part can be acted on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartAvailability {
    /// The statement is in the archive.
    Available,
    /// The site has not reached this Day yet; waiting resolves it.
    Unreleased,
    /// Part Two before Part One is accepted; submitting Part One resolves it.
    Sealed,
    /// Released and unsealed, but the statement was never scraped.
    Missing,
}

impl PartAvailability {
    /// `None` when available, otherwise the message the CLI should report.
    pub fn error(self, id: TaskId, part: u8) -> Option<String> {
        match self {
            Self::Available => None,
            Self::Unreleased => Some(format!(
                "day {} of {} has not been released (unlocks {})",
                id.day,
                id.year,
                release_label(id.year, id.day)
            )),
            Self::Sealed => Some("part 2 is sealed; submit part 1 first".to_string()),
            Self::Missing => Some(format!(
                "part {part} is not in the archive; run `harness init {id}`"
            )),
        }
    }
}

/// Check availability without touching the network. The archive and the cached
/// site state are the only evidence; a Part is only "accepted" when a Star was
/// observed.
pub fn part_availability(archive: &Path, id: TaskId, part: u8) -> PartAvailability {
    let puzzle = scrape::load_puzzle(archive, id.year, id.day).ok();

    if puzzle
        .as_ref()
        .is_some_and(|puzzle| puzzle.parts.iter().any(|entry| entry.number == part))
    {
        return PartAvailability::Available;
    }

    if !is_released(id.year, id.day) {
        return PartAvailability::Unreleased;
    }

    if part == 2 {
        let cached = RemoteDayState::load(archive, id.year, id.day).map(|state| state.part1.solved);
        let derived = puzzle.as_ref().map(|puzzle| {
            RemoteDayState::from_puzzle(id.year, id.day, puzzle, 0)
                .part1
                .solved
        });
        if !cached.or(derived).unwrap_or(false) {
            return PartAvailability::Sealed;
        }
    }

    PartAvailability::Missing
}

/// A Day releases at 05:00 UTC on Dec 1 + (day − 1).
pub fn release_unix(year: u32, day: u32) -> i64 {
    (days_from_civil(year as i64, 12, 1) + (day as i64 - 1)) * 86_400 + 5 * 3_600
}

pub fn is_released(year: u32, day: u32) -> bool {
    now_unix() >= release_unix(year, day)
}

pub fn release_label(year: u32, day: u32) -> String {
    let days = days_from_civil(year as i64, 12, 1) + (day as i64 - 1);
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T05:00Z")
}

pub fn current_year_month() -> (u32, u32) {
    let (year, month, _) = civil_from_days(now_unix().div_euclid(86_400));
    (year as u32, month)
}

pub fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0)
}

/// Howard Hinnant's `civil_from_days`, without pulling in a date crate.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if month <= 2 { y + 1 } else { y }, month, day)
}

/// Inverse of [`civil_from_days`].
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = (year - era * 400) as u64;
    let mp = if month > 2 { month - 3 } else { month + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + day as u64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_instant_is_five_utc_on_the_day() {
        assert_eq!(release_label(2025, 1), "2025-12-01T05:00Z");
        assert_eq!(release_label(2026, 2), "2026-12-02T05:00Z");
        assert_eq!(release_label(2025, 25), "2025-12-25T05:00Z");
    }

    #[test]
    fn past_days_are_released() {
        assert!(is_released(2025, 1));
        assert!(is_released(2015, 25));
    }

    #[test]
    fn answer_is_the_last_non_empty_stdout_line() {
        assert_eq!(answer_from_stdout("debug\n42\n\n"), Some("42"));
        assert_eq!(answer_from_stdout("  \n\t\n"), None);
    }

    #[test]
    fn loads_examples_from_the_scaffold_layout() {
        let dir = std::env::temp_dir().join(format!("harness-examples-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let part1 = dir.join("examples/part1");
        fs::create_dir_all(part1.join("02")).unwrap();
        fs::create_dir_all(part1.join("01")).unwrap();
        fs::create_dir_all(dir.join("examples/part2/01")).unwrap();
        fs::write(part1.join("02/input.txt"), "b\n").unwrap();
        fs::write(part1.join("02/expected.txt"), "2\n").unwrap();
        fs::write(part1.join("01/input.txt"), "a\n").unwrap();
        fs::write(part1.join("01/expected.txt"), "1\n").unwrap();
        fs::write(dir.join("examples/part2/01/input.txt"), "c\n").unwrap();
        fs::write(dir.join("examples/part2/01/expected.txt"), "3\n").unwrap();

        let tests = load_examples(&dir).unwrap();
        assert_eq!(tests.len(), 3);
        assert_eq!(tests[0].input, "a\n", "cases sort within a part");
        assert_eq!(tests[1].input, "b\n");
        assert_eq!(tests[2].part, 2);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejected_answers_are_remembered_and_removed() {
        let dir = std::env::temp_dir().join(format!("harness-rejected-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let id = TaskId::new(2015, 1);
        let day_dir = scrape::puzzle_dir(&dir, id.year, id.day);
        fs::create_dir_all(&day_dir).unwrap();
        fs::write(day_dir.join("answers.json"), r#"{"1":"wrong"}"#).unwrap();

        append_submission(
            &dir,
            id,
            &Submission {
                at: 1,
                part: 1,
                answer: "wrong".to_string(),
                status: "rejected".to_string(),
                verdict: Some("incorrect".to_string()),
                message: "not the right answer".to_string(),
                wait_seconds: None,
            },
        )
        .unwrap();

        assert!(is_rejected(&dir, id, 1, "wrong"));
        remove_recorded_answer(&dir, id, 1, "wrong").unwrap();
        let answers = fs::read_to_string(day_dir.join("answers.json")).unwrap();
        assert!(!answers.contains("wrong"));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn part_availability_distinguishes_unreleased_sealed_and_missing() {
        use aoc_archive::model::Part;

        let dir = std::env::temp_dir().join(format!("harness-parts-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let id = TaskId::new(2015, 1);
        let day_dir = scrape::puzzle_dir(&dir, id.year, id.day);
        fs::create_dir_all(&day_dir).unwrap();
        let puzzle = Puzzle {
            year: id.year,
            day: id.day,
            title: "Example".to_string(),
            url: String::new(),
            fetched_at: 0,
            authenticated: false,
            parts: vec![Part {
                number: 1,
                heading: String::new(),
                markdown: String::new(),
                html: String::new(),
                examples: Vec::new(),
            }],
            answers: vec![None],
            input: None,
        };
        fs::write(
            day_dir.join("puzzle.json"),
            serde_json::to_string(&puzzle).unwrap(),
        )
        .unwrap();

        assert_eq!(part_availability(&dir, id, 1), PartAvailability::Available);
        assert_eq!(
            part_availability(&dir, id, 2),
            PartAvailability::Sealed,
            "Part Two before Part One is accepted"
        );

        // A Star for Part One makes Part Two available on the site, so its
        // absence from the archive is now a capture problem, not sealing.
        let mut state = RemoteDayState::new(id.year, id.day);
        state.part1.solved = true;
        state.stars = 1;
        state.save(&dir).unwrap();
        assert_eq!(part_availability(&dir, id, 2), PartAvailability::Missing);

        assert_eq!(
            part_availability(&dir, TaskId::new(2100, 1), 1),
            PartAvailability::Unreleased
        );

        let _ = fs::remove_dir_all(dir);
    }
}
