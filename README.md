# harness

A small, human-driven Advent of Code helper. It fetches a Day, scaffolds one
Python solution, extracts the Examples, imports your Input when a session is
available, and runs everything. You write the solution; there is no model loop
and no solver.

## Install

Requires a Rust toolchain with edition 2024 support.

```sh
cargo install --path . --locked
```

Cargo puts `harness` in `~/.cargo/bin`; make sure that directory is on `PATH`.
From a clone or remote repository, name the package:

```sh
cargo install --git <repo-url> harness --locked
```

## Quick start

```sh
harness init 2025/2      # fetch, extract examples, import input, scaffold solve.py
harness run 2025/2       # every example, then the real input
harness submit 2025/2-1  # run solve.py and post Part 1
```

After an accepted Part One, pull Part Two:

```sh
harness init 2025/2 --refresh
```

## Addresses

A Day is always fully qualified: `YYYY/D` (for example `2025/2`). Append `-P`
to name one Part: `2025/2-1` or `2025/2-2`.

- `init` takes a whole Day.
- `run` takes a Day or a Day+Part; without a Part it runs every Part.
- `submit` requires the Part, because submission is irreversible.

Spans are not addresses. This tool works one Day at a time.

## Commands

| Command | Purpose | Arguments |
| --- | --- | --- |
| `init <day>` | Fetch the Puzzle, Examples, Input, and scaffold `solve.py` | `--refresh`, `--refresh-examples`, `--input FILE`, `--force` |
| `run <day>[-<part>]` | Run the Examples and the real Input | `--examples`, `--cmd CMD` |
| `submit <day>-<part>` | Post one Answer | optional `ANSWER`, `--cmd CMD` |

There are no global flags. `.aoc/` and `solutions/` are always relative to the
working directory.

### `init`

`init` is idempotent: it fetches only what is missing, extracts Examples only
when a Part has no case directory, and writes `solve.py` only when absent.
`--force` replaces the template and regenerates the Examples.

- **Session optional.** Without `AOC_SESSION`, `init` fetches the public
  Puzzle (Part One) and skips the Input and Part Two. With a session, it also
  imports the Input and captures Part Two when the account has solved Part One.
- **`--refresh`** refetches the Puzzle. Use it after Part One is accepted to
  pull Part Two.
- **`--input FILE`** imports an Input by hand. Bytes are stored exactly,
  including the trailing newline.
- **`--force`** replaces `solve.py` and the generated `examples/` tree,
  bypassing the extraction cache.
- **`--refresh-examples`** replaces only the generated `examples/` tree,
  bypassing the cache. Use it to recover from a partial or wrong extraction
  without touching `solve.py`.
- A Day that has not unlocked is refused.

`init` prints where the Puzzle, Examples, and Input landed.

### `run`

Bare `run` executes every Example case, then the real Input, for every Part in
the captured Puzzle. It never stops at the first failure.

`--examples` runs only the Example cases and skips the real Input, which is
handy while you are still prototyping a Solution.

`solve.py`'s stdout and stderr are streamed as each case runs. The harness still
captures the output to extract the Answer, but it does not repeat the streamed
stdout/stderr in the failure report.

```
2025/2 — Inventory Management

part 1
  example 01  PASS  12ms
    input:
      1,2,3
    expected: 42
  input       PASS  answer=1234  15ms
```

Every Example prints its full input and expected Answer, so a mis-extracted
case is visible. On failure the report adds the actual Answer, the exit code,
and stdout/stderr. The real Input is never echoed — only its Answer and timing.

If no Input has been imported, `run` executes the Examples and tells you how to
import one. Exit status is 0 only when every case passed.

### `submit`

```sh
harness submit 2025/2-1              # run solve.py and submit its output
harness submit 2025/2-1 1078         # submit a literal answer
```

`submit` requires `AOC_SESSION`. It posts the Answer, prints the site's verdict,
and writes nothing locally: no answers file, no submission log, no cooldown
cache. Advent of Code owns submission state.

On an accepted Part One, if the archived Puzzle has no Part Two yet, it prints
the `init --refresh` command. Exit status is 0 only on an accepted Answer.

## Solution contract

`solve.py` is run with `python3`. It receives:

- the Input on **stdin**;
- the Part (`1` or `2`) as the **first argument**;
- nothing else: no environment variables.

It writes the Answer on **stdout**; only the last non-empty line counts. Send
logging and diagnostics to **stderr**.

```python
import sys


def part1(data: str) -> str:
    ...


def part2(data: str) -> str:
    ...


part = int(sys.argv[1])
data = sys.stdin.read()
print(part1(data) if part == 1 else part2(data))
```

Use `--cmd` for anything else. It is run as `sh -c '<cmd>' harness <part>`, so
the Part is `$1`:

```sh
harness run 2025/2 --cmd 'node solve.js "$1"'
```

## Examples

`init` asks the `opencode` CLI to read the captured statement and return
structured Examples, then writes them to
`solutions/<year>/<day>/examples/part<N>/<NN>/{input.txt,expected.txt}`. Edit or
add cases there; `run` reads that directory.

- Results are cached at `.aoc/<year>/<day>/examples.json`, keyed by the
  statement.
- An existing `examples/part<N>/` directory is never rewritten. A new Part gets
  its own directory; an existing one is left byte-for-byte.
- `--refresh-examples` discards the Examples and asks OpenCode again, leaving
  `solve.py` alone; `--force` also replaces `solve.py`.
- Extraction runs in an empty temporary directory, and a case whose input does
  not appear in the statement is dropped, so the model cannot import another
  Day's Examples by browsing the archive.
- If OpenCode is missing or returns nothing usable, `init` warns and continues.
  `run` still works on the real Input, and you can add cases by hand.

Extraction defaults to a text model, `opencode/deepseek-v4.1-flash-free`, because
the configured OpenCode default can be a tool-call-only model that never
returns final text. Override it through the environment:

```sh
HARNESS_EXTRACT_MODEL=openrouter/anthropic/claude-sonnet-4 harness init 2025/2
HARNESS_OPENCODE_BIN=/path/to/opencode harness init 2025/2
```

The harness stores no model credentials and talks to no provider. It runs:

```sh
opencode run --model <model> --format json --archived --thinking \
  --file .aoc/2025/02/puzzle.md "<prompt>"
```

## Session cookie

AoC reveals Part Two after you solve Part One while logged in. A session cookie
also unlocks your Input and submission. Get the value from DevTools →
Application/Storage → Cookies → `adventofcode.com` → `session`, then put it in
`.env` (gitignored) or the environment:

```sh
echo 'AOC_SESSION=...' >> .env
```

`AOC_SESSION` is read at runtime and never written to disk.

## Archive

Everything fetched lives under the gitignored `.aoc/`:

```
.aoc/
└── 2025/
    └── 02/
        ├── puzzle.json     # title, Parts (number, heading, markdown), fetched_at
        ├── puzzle.md       # rendered statement, for reading
        ├── examples.json   # cached OpenCode extraction
        └── input.txt       # only with a session or --input
```

There is no raw HTTP cache and no index: the parsed Day is the cache. `init`
fetches only when the Day is absent or `--refresh` is set.

## Data policy

Advent of Code is free to use, not free to copy. Puzzle text and Inputs are
Eric Wastl's work, and the site asks that they not be redistributed. This repo:

- writes everything it downloads to a **gitignored** `.aoc/` directory;
- keeps your Input in `.aoc/`, never in `solutions/`;
- makes at most one request per second;
- fetches only when `init` needs something.

Do not commit `.aoc/` or use it to publish puzzle text or Inputs.

## Logging

Logs go to stderr, so stdout stays clean for answers:

```sh
HARNESS_LOG=debug harness run 2024/1
RUST_LOG=harness=trace harness init 2024/1
```

The default is `warn`.

## Scope

Working end to end:

- `init` in one step: fetch + extract + import + scaffold
- a one-command loop: `init` → edit `solve.py` → `run` → `submit`
- Examples with expected Answers, extracted by OpenCode and cached
- Inputs fetched with a session or imported by hand
- thin submission; AoC remains the source of truth

Deliberately not in scope:

- an automated or model-driven solver
- bulk scraping, Event-wide selections, or archive browsing
- a local mirror of stars, answers, submissions, or cooldowns
- harness-side model auth, provider config, or an HTTP LLM client
- languages other than the one `solve.py` you write (use `--cmd`)
