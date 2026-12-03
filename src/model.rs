use serde::{Deserialize, Serialize};

/// One half ("part") of a Day's puzzle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Part {
    /// 1 or 2.
    pub number: u8,
    /// Raw heading text, e.g. "--- Day 1: Historian Hysteria ---".
    pub heading: String,
    /// Statement rendered as Markdown.
    pub markdown: String,
}

/// A captured Day: its title and each Part that AoC has revealed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Puzzle {
    pub year: u32,
    pub day: u32,
    pub title: String,
    pub url: String,
    /// Unix seconds when this record was scraped.
    pub fetched_at: u64,
    pub parts: Vec<Part>,
}

impl Puzzle {
    /// Part Two is only rendered by AoC once Part One has been solved, so a
    /// public scrape can legitimately contain just one Part.
    pub fn is_complete(&self) -> bool {
        self.parts.iter().any(|part| part.number == 2)
    }

    pub fn part(&self, number: u8) -> Option<&Part> {
        self.parts.iter().find(|part| part.number == number)
    }
}
