//! Submit one Answer to adventofcode.com.
//!
//! The site owns submission state. The harness posts the Answer, reads the
//! verdict, and writes nothing locally: no answers file, no submission log, no
//! cooldown cache.

use anyhow::{Context, Result, bail};
use scraper::Html;

use crate::aoc::Day;
use crate::client::Fetcher;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitStatus {
    Accepted,
    Rejected,
    TooSoon,
    WrongLevel,
    Unknown,
}

impl SubmitStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
            Self::TooSoon => "too soon",
            Self::WrongLevel => "wrong level",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SubmitReport {
    pub status: SubmitStatus,
    pub message: String,
}

/// Your adventofcode.com session cookie, if one is configured.
pub fn session_cookie() -> Option<String> {
    std::env::var("AOC_SESSION")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

pub fn submit(day: Day, part: u8, answer: &str) -> Result<SubmitReport> {
    if !(1..=2).contains(&part) {
        bail!("part must be 1 or 2");
    }
    let cookie =
        session_cookie().context("submit needs AOC_SESSION; set it in .env or the environment")?;
    let mut fetcher = Fetcher::new(Some(cookie));
    let html = fetcher.submit_answer(day.year, day.day, part, answer)?;
    Ok(parse_submission(&html))
}

/// Parse the HTML returned by `POST /{year}/day/{day}/answer`.
pub fn parse_submission(html: &str) -> SubmitReport {
    let doc = Html::parse_document(html);
    let text = doc.root_element().text().collect::<Vec<_>>().join(" ");
    let message = truncate(text.split_whitespace().collect::<Vec<_>>().join(" "), 500);
    let lower = message.to_lowercase();

    let status = if lower.contains("that's the right answer")
        || lower.contains("that’s the right answer")
    {
        SubmitStatus::Accepted
    } else if lower.contains("too recently") || lower.contains("left to wait") {
        SubmitStatus::TooSoon
    } else if lower.contains("right level") || lower.contains("already complete") {
        SubmitStatus::WrongLevel
    } else if lower.contains("not the right answer") {
        SubmitStatus::Rejected
    } else {
        SubmitStatus::Unknown
    };

    SubmitReport { status, message }
}

fn truncate(text: String, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text;
    }
    let mut out: String = text.chars().take(limit).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_correct_submission() {
        let report = parse_submission(
            "<main><article><p>That's the right answer! You are one gold star closer.</p></article></main>",
        );
        assert_eq!(report.status, SubmitStatus::Accepted);
    }

    #[test]
    fn parses_wrong_submission() {
        let report = parse_submission(
            "<main><article><p>That's not the right answer; try again.</p></article></main>",
        );
        assert_eq!(report.status, SubmitStatus::Rejected);
    }

    #[test]
    fn parses_cooldown() {
        let report = parse_submission(
            "<main><article><p>You gave an answer 3m 20s ago; please wait 10m 5s left to wait.</p></article></main>",
        );
        assert_eq!(report.status, SubmitStatus::TooSoon);
    }

    #[test]
    fn parses_wrong_level() {
        let report = parse_submission(
            "<main><article><p>You don't seem to be solving the right level. Did you already complete it?</p></article></main>",
        );
        assert_eq!(report.status, SubmitStatus::WrongLevel);
    }
}
