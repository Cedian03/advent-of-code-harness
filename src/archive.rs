//! The local archive: one directory per Day under `.aoc/`.
//!
//! Fetching is lazy. `init` calls [`fetch_day`], which reuses a stored Puzzle
//! unless it is missing, `refresh` is set, or a Session can upgrade a public
//! capture with Part Two and the Input. There is no raw HTTP cache: the parsed
//! Day is the cache.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::aoc::{self, Day};
use crate::client::Fetcher;
use crate::html;
use crate::model::Puzzle;

/// Fetch a Day into the archive unless it is already stored.
pub fn fetch_day(
    archive: &Path,
    day: Day,
    cookie: Option<String>,
    refresh: bool,
) -> Result<Puzzle> {
    let dir = puzzle_dir(archive, day);
    let cached = load_puzzle_opt(archive, day);
    let has_input = aoc::input_path(archive, day).is_file();
    let authenticated = cookie.is_some();

    // A Session can upgrade a public capture that lacks Part Two or the Input.
    let needs_refetch = refresh
        || cached.is_none()
        || (authenticated
            && cached
                .as_ref()
                .is_some_and(|puzzle| !puzzle.is_complete() || !has_input));

    if !needs_refetch {
        return Ok(cached.expect("needs_refetch is false only when a Puzzle is stored"));
    }

    let mut fetcher = Fetcher::new(cookie);
    let page = fetcher.day(day.year, day.day)?;
    let input = fetcher.input(day.year, day.day)?;
    let mut puzzle = html::parse_day(day.year, day.day, &page);

    // A public refetch must not drop Part Two that a Session captured earlier.
    if let Some(cached) = &cached {
        for part in &cached.parts {
            if puzzle.part(part.number).is_none() {
                puzzle.parts.push(part.clone());
            }
        }
        puzzle.parts.sort_by_key(|part| part.number);
    }

    fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let puzzle_path = dir.join("puzzle.json");
    fs::write(&puzzle_path, serde_json::to_string_pretty(&puzzle)?)
        .with_context(|| format!("writing {}", puzzle_path.display()))?;
    let markdown_path = dir.join("puzzle.md");
    fs::write(&markdown_path, render_puzzle_md(&puzzle))
        .with_context(|| format!("writing {}", markdown_path.display()))?;
    if let Some(input) = input {
        let input_path = dir.join("input.txt");
        fs::write(&input_path, input)
            .with_context(|| format!("writing {}", input_path.display()))?;
    }

    Ok(puzzle)
}

pub fn puzzle_dir(archive: &Path, day: Day) -> PathBuf {
    archive
        .join(day.year.to_string())
        .join(format!("{:02}", day.day))
}

pub fn load_puzzle(archive: &Path, day: Day) -> Result<Puzzle> {
    let path = puzzle_dir(archive, day).join("puzzle.json");
    let text = fs::read_to_string(&path)
        .with_context(|| format!("no archived puzzle at {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

pub fn load_puzzle_opt(archive: &Path, day: Day) -> Option<Puzzle> {
    let text = fs::read_to_string(puzzle_dir(archive, day).join("puzzle.json")).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn write_input(archive: &Path, day: Day, bytes: &[u8]) -> Result<PathBuf> {
    let path = aoc::input_path(archive, day);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))?;
    Ok(path)
}

pub fn render_puzzle_md(puzzle: &Puzzle) -> String {
    let mut md = String::new();
    md.push_str(&format!(
        "# {} Day {}: {}\n\nSource: <{}>\n\n",
        puzzle.year, puzzle.day, puzzle.title, puzzle.url
    ));

    for part in &puzzle.parts {
        let name = match part.number {
            1 => "One",
            _ => "Two",
        };
        md.push_str(&format!("## Part {name}\n\n"));
        md.push_str(&strip_leading_heading(&part.markdown));
        md.push_str("\n\n");
    }

    if !puzzle.is_complete() {
        md.push_str(
            "## Part Two\n\n_Not captured: AoC reveals Part Two after Part One is solved with a \
             logged-in session._\n",
        );
    }

    md
}

/// Drop the article's own "## Day N: Title" heading, which duplicates the
/// document title.
fn strip_leading_heading(markdown: &str) -> String {
    let markdown = markdown.trim_start();
    if let Some(rest) = markdown.strip_prefix("## ") {
        if let Some((_, body)) = rest.split_once('\n') {
            return body.trim_start().to_string();
        }
        return String::new();
    }
    markdown.to_string()
}
