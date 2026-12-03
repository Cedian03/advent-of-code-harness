# AGENTS.md

This repository is a single Rust crate at the root. `src/main.rs` is the CLI; the library modules in `src/` handle fetching, parsing, extraction, and running.

## Commits

- Use one-line Conventional Commits, e.g. `feat: add python scaffold` or `docs: document the run loop`.
- Commit after each coherent change as work goes on; do not leave completed work uncommitted.
- Keep commit subjects short and do not add a body.

## Checks

- Run `cargo fmt --all` and `cargo test` before committing.
