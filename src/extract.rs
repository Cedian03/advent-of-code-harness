//! Extract Example tests from a statement with the `opencode` CLI.
//!
//! The harness does not hold model credentials. It asks a locally installed
//! and configured OpenCode to read the captured statement and return a JSON
//! array of Examples, then validates and caches them.

use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::aoc::{Day, TestCase};
use crate::archive;

const PROMPT: &str = r#"You extract worked examples from an Advent of Code statement.

The attached file is the full statement in Markdown. Find every example that
shows BOTH:
- a literal example input (the code block, list, or map the puzzle tells you to
  use), and
- the expected answer/output stated for that same example.

Return ONLY a JSON array. No prose, no explanation, no Markdown fence.

Each element must have exactly these keys:
{"part": 1, "input": "...", "expected": "..."}

Rules:
- part is 1 or 2, taken from the Part section the example appears in.
- input is the literal program/data the puzzle tells you to run, not an
  annotated diagram, walkthrough, or explanation of a run.
- Preserve the example input exactly, including punctuation, whitespace, and
  newlines. Encode newlines as \n inside the JSON string.
- expected is only the final answer (a number or short string), not the
  surrounding sentence.
- If one example has several inputs or several answers, split it into the
  smallest complete cases that can be run independently.
- Do not invent, translate, or reformat examples.
- Omit any example that lacks a clear expected answer.
- If there are no usable examples, return [].

Think through the statement carefully before answering. Your final message must
contain only the JSON array; keep reasoning out of it.

Do not use tools. Read only the attached statement."#;

#[derive(Debug, Deserialize)]
struct Extracted {
    part: u8,
    input: String,
    expected: String,
}

/// Ask the OpenCode CLI for Examples. `opencode` is the executable name or
/// path; `statement` is the captured `puzzle.md`.
pub fn examples_with_opencode(
    opencode: &Path,
    statement: &Path,
    model: Option<&str>,
) -> Result<Vec<TestCase>> {
    // The attachment must stay valid no matter where OpenCode runs.
    let statement = statement
        .canonicalize()
        .unwrap_or_else(|_| statement.to_path_buf());
    let statement_text = fs::read_to_string(&statement)
        .with_context(|| format!("reading {}", statement.display()))?;

    // Run in an empty directory: a model that ignores "do not use tools" then
    // cannot wander the archive and import another Day's examples.
    let scratch = ScratchDir::create()?;

    let mut command = Command::new(opencode);
    command
        .current_dir(scratch.path())
        .arg("run")
        .arg("--format")
        .arg("json")
        .arg("--archived")
        // Reasoning is emitted as separate `reasoning` events; `collect_text`
        // ignores them and reads only the final answer.
        .arg("--thinking")
        .arg("--file")
        .arg(&statement);
    if let Some(model) = model {
        command.arg("--model").arg(model);
    }
    command.arg(PROMPT);

    let output = command
        .output()
        .with_context(|| format!("running {} (is OpenCode installed?)", opencode.display()))?;

    if !output.status.success() {
        bail!(
            "opencode exited with {}: {}",
            output.status,
            tail(&String::from_utf8_lossy(&output.stderr))
        );
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let reply = collect_text(&stdout);
    if reply.trim().is_empty() {
        bail!("opencode returned no text (output: {})", tail(&stdout));
    }

    let (tests, dropped) = retain_from_statement(&statement_text, parse_examples(&reply)?);
    if dropped > 0 {
        tracing::warn!(
            dropped,
            "discarded extracted example(s) whose input is not in the statement"
        );
    }
    Ok(tests)
}

/// Keep only Examples whose input appears in the statement. Extraction can
/// otherwise pick up a cached case from another Day.
fn retain_from_statement(statement: &str, tests: Vec<TestCase>) -> (Vec<TestCase>, usize) {
    let statement = normalized(statement);
    let mut kept = Vec::new();
    let mut dropped = 0;
    for test in tests {
        let input = normalized(&test.input);
        if input.is_empty() || !statement.contains(&input) {
            dropped += 1;
            continue;
        }
        kept.push(test);
    }
    (kept, dropped)
}

/// Compare statement and input modulo line-ending and trailing-space noise.
fn normalized(text: &str) -> String {
    let mut out = String::new();
    for (index, line) in text.lines().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        out.push_str(line.trim_end());
    }
    out.trim().to_string()
}

/// A private directory for one extraction run, removed on drop.
struct ScratchDir(PathBuf);

impl ScratchDir {
    fn create() -> Result<Self> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or_default();
        let path =
            std::env::temp_dir().join(format!("harness-extract-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path)
            .with_context(|| format!("creating scratch directory {}", path.display()))?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// OpenCode's `--format json` is JSON Lines: keep the assistant's text parts.
fn collect_text(stdout: &str) -> String {
    let mut text = String::new();
    for line in stdout.lines() {
        let Ok(event) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if event.get("type").and_then(|value| value.as_str()) != Some("text") {
            continue;
        }
        // `--thinking` produces separate `reasoning` parts; only the final
        // assistant text is an answer.
        if event.pointer("/part/type").and_then(|value| value.as_str()) != Some("text") {
            continue;
        }
        let Some(chunk) = event.pointer("/part/text").and_then(|value| value.as_str()) else {
            continue;
        };
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(chunk);
    }
    text
}

/// Accept a bare array or an array embedded in prose or an object.
fn parse_examples(reply: &str) -> Result<Vec<TestCase>> {
    let start = reply
        .find('[')
        .with_context(|| format!("no JSON array in the reply: {}", tail(reply)))?;

    // A streaming deserializer stops at the end of the first array, so prose
    // after the JSON (or a closing fence) is ignored.
    let raw: Vec<Extracted> = serde_json::Deserializer::from_str(&reply[start..])
        .into_iter::<Vec<Extracted>>()
        .next()
        .context("no JSON array in the reply")?
        .with_context(|| format!("invalid example JSON: {}", tail(&reply[start..])))?;

    let mut tests = Vec::new();
    for example in raw {
        if !(1..=2).contains(&example.part) {
            continue;
        }
        let expected = example.expected.trim();
        if expected.is_empty() {
            continue;
        }
        tests.push(TestCase {
            part: example.part,
            input: example.input,
            expected: expected.to_string(),
        });
    }
    Ok(tests)
}

#[derive(Debug, Serialize, Deserialize)]
struct CachedExamples {
    source_hash: String,
    examples: Vec<TestCase>,
}

fn cache_path(archive: &Path, day: Day) -> PathBuf {
    archive::puzzle_dir(archive, day).join("examples.json")
}

/// Stable within this toolchain; the cache is local and disposable.
fn source_hash(text: &str) -> String {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

/// Reuse a previous extraction unless the statement changed. Foreign cases are
/// dropped so a cache written from a bad extraction cannot resurface.
pub fn cached_examples(archive: &Path, day: Day, statement: &str) -> Option<Vec<TestCase>> {
    let text = fs::read_to_string(cache_path(archive, day)).ok()?;
    let cache: CachedExamples = serde_json::from_str(&text).ok()?;
    if cache.source_hash != source_hash(statement) {
        return None;
    }
    Some(retain_from_statement(statement, cache.examples).0)
}

pub fn cache_examples(
    archive: &Path,
    day: Day,
    statement: &str,
    examples: &[TestCase],
) -> Result<()> {
    let path = cache_path(archive, day);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let cache = CachedExamples {
        source_hash: source_hash(statement),
        examples: examples.to_vec(),
    };
    fs::write(&path, serde_json::to_string_pretty(&cache)?)
        .with_context(|| format!("writing {}", path.display()))
}

fn tail(text: &str) -> String {
    const LIMIT: usize = 1_500;
    let trimmed = text.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= LIMIT {
        return trimmed.to_string();
    }
    let tail: String = chars[chars.len() - LIMIT..].iter().collect();
    format!("…{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_text_parts_from_jsonl() {
        let stdout = concat!(
            r#"{"type":"step_start","part":{"type":"step-start"}}"#,
            "\n",
            r#"{"type":"reasoning","part":{"type":"reasoning","text":"ignore [{\"part\":9}]"}}"#,
            "\n",
            r#"{"type":"text","part":{"type":"text","text":"[{\"part\":1,\"input\":\"3\\n\",\"expected\":\"4\"}]"}}"#,
            "\n",
            r#"{"type":"step_finish","part":{"type":"step-finish"}}"#,
            "\n",
        );
        let tests = parse_examples(&collect_text(stdout)).unwrap();
        assert_eq!(tests.len(), 1);
        assert_eq!(tests[0].part, 1);
        assert_eq!(tests[0].input, "3\n");
        assert_eq!(tests[0].expected, "4");
    }

    #[test]
    fn accepts_an_array_inside_prose_or_a_fence() {
        let reply =
            "Here you go:\n```json\n[{\"part\":2,\"input\":\"a\",\"expected\":\"b\"}]\n```\n";
        let tests = parse_examples(reply).unwrap();
        assert_eq!(tests.len(), 1);
        assert_eq!(tests[0].part, 2);
    }

    #[test]
    fn drops_invalid_parts_and_empty_answers() {
        let reply = r#"[
            {"part":3,"input":"x","expected":"y"},
            {"part":1,"input":"x","expected":"  "},
            {"part":1,"input":"x","expected":"ok"}
        ]"#;
        let tests = parse_examples(reply).unwrap();
        assert_eq!(tests.len(), 1);
        assert_eq!(tests[0].expected, "ok");
    }

    #[test]
    fn keeps_only_examples_whose_input_is_in_the_statement() {
        let statement = "For example:\n```\n#..#\n.##.\n##..\n#..#\n```\ncontains 2 squares.";
        let tests = vec![
            TestCase {
                part: 1,
                input: "#..#\r\n.##. \r\n##..\r\n#..#".to_string(),
                expected: "2".to_string(),
            },
            TestCase {
                part: 2,
                input: "11-22,95-115".to_string(),
                expected: "4174379265".to_string(),
            },
        ];
        let (kept, dropped) = retain_from_statement(statement, tests);
        assert_eq!(dropped, 1);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].part, 1);
    }
}
