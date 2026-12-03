//! Advent of Code support harness.
//!
//! Fetches a Day, scaffolds a solution, and runs it against the examples and
//! your personal input. There is no model loop: the harness assists a human
//! solving the puzzle.

pub mod address;
pub mod aoc;
pub mod client;
pub mod extract;
pub mod html;
pub mod model;
pub mod part;
pub mod remote;
pub mod runner;
pub mod scrape;
pub mod site;
