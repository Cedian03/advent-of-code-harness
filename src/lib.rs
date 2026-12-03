//! Advent of Code support harness.
//!
//! Fetches a Day, scaffolds a `solve.py`, and runs it against the examples and
//! your personal Input. There is no model loop: the harness assists a human
//! solving the puzzle.

pub mod address;
pub mod aoc;
pub mod archive;
pub mod client;
pub mod extract;
pub mod html;
pub mod model;
pub mod remote;
pub mod runner;
