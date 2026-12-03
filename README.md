# harness

An Advent of Code support harness. It fetches a puzzle, scaffolds a solution
workspace, materializes the example tests, and runs your code against both the
examples and your personal input. You write the solution; the harness keeps the
boring parts out of the way.

There is no model loop and no API key to configure. The only network access is
to `adventofcode.com`, and only when you ask for it.

## Layout

```
crates/
├── aoc-archive/   # library: HTTP client, HTML→Markdown, puzzle model, scraper
└── harness/       # main binary: fetch, scaffold, run, submit
.aoc/              # local puzzle cache (gitignored)
solutions/         # one workspace per solved day (gitignored, yours to keep)
```

## Installation

Requires a Rust toolchain with edition 2024 support. Install the binary from
this checkout:

```sh
cargo install --path crates/harness --locked
```

Cargo puts `harness` in `~/.cargo/bin`; make sure that directory is on `PATH`.
From a clone or remote repository, name the workspace package:

```sh
cargo install --git <repo-url> harness --locked
```

After that, use `harness` directly (or `cargo run -p harness --` while
developing in the workspace):

```sh
harness init 2025/1
harness run 2025/1 --examples
```

`cargo build --release` also works; the binary is
`target/release/harness`.

## Quick start

```sh
# Fetch the statement + examples + input and scaffold the workspace.
harness init 2025/1
```

That creates:

```
solutions/2025/01/
├── solve.py       # empty part1/part2 skeleton
└── examples/
    └── part1/
        └── 01/
            ├── input.txt
            └── expected.txt
```

Edit `solve.py`, then iterate:

```sh
harness run 2025/1 --examples   # every example case
harness run 2025/1              # real input (examples if none)
harness run 2025/1 --part all   # both parts on the real input
```

If no personal input has been imported yet, `harness run <day>` falls back to
the example tests instead of failing, so you can iterate before fetching it.

## Commands

| Command | Purpose |
| --- | --- |
| `init <day>` | Fetch the Day and scaffold its workspace |
| `run <day>` | Run the solution on examples or the real input |
| `submit <day>` | Post an answer to adventofcode.com |
| `show <day>` | Print the captured statement |
| `list [selection]` | Report archive and solution state |
| `next` | Pick the next Day without a recorded answer |
| `scrape [selection]` | Bulk-fetch statements (and inputs, with a session) |
| `input <day>` | Import a personal input manually |

A Day is always fully qualified (`2025/1`), an Event is `2024`, and repeating
addresses builds a **Selection**: duplicates collapse and Days run in ascending
order. `scrape 2015-2025` is not an address; expand spans in the shell:

```sh
harness scrape 20{15..25}
harness scrape 2025/{1..25}
harness list 2024 2025/1
```

PowerShell has no brace expansion, so write the span out there.

### `init` fetches automatically

`init` is the one command you need at the start of a Day. It:

1. checks that the Day has been released;
2. scrapes the statement;
3. extracts examples with OpenCode, reusing a cached result when the statement
   has not changed;
4. fetches the input and Part Two when `AOC_SESSION` is set;
5. writes `solve.py` (or `solve.rs` with `--lang rust`) and `examples/` if
   they do not exist.

An existing solution file is left alone; pass `--force` to replace it. Generated
example directories carry a `.generated` marker and are refreshed on each
`init`; a hand-written `examples/` directory is preserved unless you pass
`--force`.

Useful flags:

```sh
harness init 2025/1 --no-fetch        # scaffold from the cache, no network
harness init 2025/1 --refresh         # refetch the statement
harness init 2025/1 --input ~/aoc-inputs/2025-01.txt
harness init 2025/1 --lang rust       # scaffold solve.rs instead of solve.py
harness init 2025/1 --extract         # force a fresh extraction (ignore cache)
harness init 2025/1 --no-extract      # heuristic only, never call OpenCode
harness init 2025/1 --force           # overwrite the template / examples/
```

If the input cannot be fetched (no session), the scaffold still works for the
examples; add your input with `harness input` and re-run.

### Session cookie (optional, required for inputs and submission)

Public pages only carry Part One: AoC reveals Part Two after you solve Part One
while logged in. A session cookie also unlocks your puzzle inputs and the
answers you have already submitted.

Get the value from DevTools → Application/Storage → Cookies →
`adventofcode.com` → `session`. Put it in `.env` (gitignored) or the
environment:

```sh
# .env supports both "AOC_SESSION=..." and "export AOC_SESSION=..."
echo 'AOC_SESSION=...' >> .env
harness init 2025/1
```

The cookie is read at runtime and never written to disk. It also adds Part Two
statements for days that account has solved, and previously submitted answers.

### Importing your input without a session

Inputs are personal to your AoC account, so without a session they cannot be
fetched. Import yours with `--file`, or paste and press Ctrl-D:

```sh
harness input 2025/1 --file ~/aoc-inputs/2025-01.txt
harness input 2025/1
```

It lands in `.aoc/<year>/<day>/input.txt` (gitignored, never copied into
`solutions/`). Import the bytes exactly as AoC gave them, including the
trailing newline. `harness list 2025` shows whether an input is present.

### Submitting

Submission is manual and separate from running:

```sh
# Submit the output of the solution
harness submit 2025/1 --part 1

# Or submit an answer directly
harness submit 2025/1 --part 1 1078
```

`submit` requires `AOC_SESSION`. A rejected answer is remembered and never
posted twice. When Part One is accepted, the Day is refetched; run `init` again
to fetch and scaffold Part Two:

```sh
harness submit 2025/1 --part 1
harness init 2025/1
```

Wrong submissions follow AoC's cooldown; the harness reports the remaining wait.

## Scaffold and solution contract

A solution lives in `solutions/<year>/<day>/` and is one of:

- `solve` — an executable;
- `solve.py` — run with `python3`;
- `solve.rs` — compiled with `rustc -O` into `target/aoc/` when it changes.

`init` scaffolds Python by default; use `--lang rust` for a Rust template:

```sh
harness init 2025/1                 # creates solve.py
harness init 2025/1 --lang rust     # creates solve.rs
```

Python needs no build step: the harness runs `python3 solve.py` on every case.
Rust is compiled with `rustc -O` on demand. Discovery order is `solve`, then
`solve.py`, then `solve.rs`; `--cmd` overrides all three for any other language
or setup.

The program receives the puzzle input on **stdin**, writes the answer on
**stdout**, and reads the part number (`1` or `2`) from the `AOC_PART`
environment variable. `AOC_YEAR` and `AOC_DAY` are set too.

Only the last non-empty line of stdout is treated as the answer; send logging
and diagnostics to stderr.

## Example tests

`init` materializes each runnable test as
`examples/part<N>/<NN>/{input.txt,expected.txt}`. `run --examples` reads that
directory when it exists (falling back to the archive's detected examples), so
editing or adding a case on disk changes what runs.

`run --examples` defaults to **all Parts** and runs every case as its own
process. A failing case is reported and the next one still runs; the harness
never asks the solution to loop over examples itself. The same applies to
`run --part all` on the real input.

The scraper still has a local heuristic (code blocks introduced as examples,
paired with a nearby emphasized answer), but it is only a fallback. The
heuristic can mis-pair a walkthrough with an answer from another paragraph, so
`init` does not trust it when extraction is available.

### LLM extraction with OpenCode

By default, `init` asks the `opencode` CLI to read the captured statement and
return structured examples. Results are cached per Day and reused until the
statement changes. Force a fresh extraction, or disable the model entirely:

```sh
harness init 2025/1 --extract
harness init 2025/1 --no-extract

# Pick a model understood by your OpenCode config
harness init 2025/1 --extract --extract-model openrouter/anthropic/claude-sonnet-4
```

The harness does **not** store model credentials or talk to a provider. It runs:

```sh
opencode run --format json --archived --thinking --file .aoc/2025/01/puzzle.md "<extraction prompt>"
```

`--thinking` lets the model reason before answering; the reasoning events are
ignored and only the final text is parsed. OpenCode handles auth, model
selection, and routing. The harness validates the JSON, writes the example
files, and caches the result at `.aoc/<year>/<day>/examples.llm.json`.

If OpenCode is missing, unauthenticated, or returns no usable examples, `init`
warns and keeps the local heuristic results. Use `--opencode <path>` to point at
a specific binary; `--no-extract` keeps `init` fully local.

## Data policy

Advent of Code is free to use, not free to copy. Puzzle text and inputs are
Eric Wastl's work, and the site asks that they not be redistributed. This repo
therefore:

- writes everything it downloads to a **gitignored** `.aoc/` directory;
- keeps your inputs in `.aoc/` too, never in `solutions/`;
- makes at most one request per second (configurable upward, never below 1);
- caches raw responses so repeated runs do not hit the server.

Do not commit `.aoc/` or use it to publish puzzle text or inputs.

## Archive layout

```
.aoc/
├── index.json                # all years, coverage summary
├── 2024/
│   ├── index.json            # calendar days, titles, parts, tests, inputs
│   ├── 01/
│   │   ├── puzzle.json       # structured: parts, markdown, examples, answers
│   │   ├── puzzle.md         # statement as Markdown
│   │   ├── answers.json      # answers recorded after a successful submit
│   │   ├── submissions.jsonl # append-only Submit log (accepted, rejected, …)
│   │   ├── remote.json       # live stars/parts/answers snapshot
│   │   ├── examples.llm.json # cached OpenCode extraction
│   │   └── input.txt         # only with AOC_SESSION or --input
│   └── ...
└── raw/                      # cached HTTP responses (resumable scrapes)
```

`puzzle.md` is generated from `puzzle.json`; `puzzle.json` keeps the raw HTML of
each part so parsing can improve without refetching (`scrape --reparse`).

## Logging

Logs go to stderr, so stdout stays clean for answers and JSON:

```sh
harness --log-level debug run 2024/1
RUST_LOG=aoc_archive=trace,harness=debug harness scrape
```

`--log-level`, `HARNESS_LOG`, then `RUST_LOG` are checked in that order; the
default is `warn`. Debug logs include HTTP URLs/statuses, cache hits, compile
and execution timings.

Most commands accept `--json` for scripting.

## Scope

Working end to end:

- `init` in one step: fetch + scaffold + materialize examples
- manual loop: `init` → edit `solve.py` → `harness run` → `submit`
- example tests with expected outputs, via cached OpenCode extraction with a
  local heuristic fallback (no harness-side model auth)
- personal inputs fetched with a session or imported manually
- manual submission with cached stars, cooldowns, and Part Two refetch
- Day/Event Selections for `scrape`, `list`, and `show`

Deliberately not in scope:

- an automated or model-driven solver
- harness-side model auth, provider config, or an HTTP LLM client
- session persistence, branching, or context compaction
- reliable heuristic extraction for prose-heavy early years (2015–2017 still
  have gaps); OpenCode extraction is the default, and `--extract` refreshes it
