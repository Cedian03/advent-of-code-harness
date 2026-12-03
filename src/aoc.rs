use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};

/// One addressable puzzle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Day {
    pub year: u32,
    pub day: u32,
}

impl Day {
    pub fn new(year: u32, day: u32) -> Self {
        Self { year, day }
    }
}

impl fmt::Display for Day {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{:02}", self.year, self.day)
    }
}

/// One runnable Example: a sample input and the Answer it should produce.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TestCase {
    pub part: u8,
    pub input: String,
    pub expected: String,
}

/// Load the runnable Examples scaffolded next to a Solution:
/// `examples/part<N>/<NN>/{input.txt,expected.txt}`. Case directories are read
/// in lexical order, Part One before Part Two.
pub fn load_examples(solution_dir: &Path) -> Result<Vec<TestCase>> {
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

pub fn input_path(archive: &Path, day: Day) -> PathBuf {
    crate::archive::puzzle_dir(archive, day).join("input.txt")
}

/// The Answer is the last non-empty line of stdout; everything before it is
/// diagnostic output. One extractor keeps Examples and real runs in agreement.
pub fn answer_from_stdout(stdout: &str) -> Option<&str> {
    stdout
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
}

/// A Day releases at 05:00 UTC on Dec 1 + (day − 1).
pub fn release_unix(year: u32, day: u32) -> i64 {
    (days_from_civil(year as i64, 12, 1) + (day as i64 - 1)) * 86_400 + 5 * 3_600
}

pub fn is_released(year: u32, day: u32) -> bool {
    now_unix() as i64 >= release_unix(year, day)
}

pub fn release_label(year: u32, day: u32) -> String {
    let days = days_from_civil(year as i64, 12, 1) + (day as i64 - 1);
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T05:00Z")
}

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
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
}
