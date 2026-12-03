# AGENTS.md

This repository is a Rust workspace. `crates/harness` is the CLI; `crates/aoc-archive` handles fetching and parsing.

## Commits

- Use one-line Conventional Commits, e.g. `feat: add python scaffold` or `docs: document the run loop`.
- Commit after each coherent change as work goes on; do not leave completed work uncommitted.
- Keep commit subjects short and do not add a body.

## Checks

- Run `cargo fmt --all` and `cargo test --workspace` before committing.
