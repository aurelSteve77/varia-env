# varia-env

Environment generator: real data, three graphs, planted causes, validated tasks.

Part of **Varia**, a project that trains small open models to explain why a KPI deviates from its
budget, with reinforcement learning inside a real agent harness. Full specification:
[varia-common/docs/SPEC.md](https://github.com/aurelSteve77/varia-common/blob/main/docs/SPEC.md).

## What it does

Each task is one seeded draw: a slice of real data, its **causal driver graph** (where the
cause hides), its **warehouse schema graph** (where the data lives), its **lineage graph** (how the
KPI is computed), a planted cause and the hidden ground truth. Tasks that fail validation are
discarded.

Validation checks (adapted from the Hugging Face *harness adapters* post): oracle answer gets full
credit, doing nothing scores ≤ 0, a neighbouring wrong answer is rejected, replay is deterministic,
and the planted cause is identifiable above the natural noise.

## Layout

```text
src/varia_env/
├── graphs/          # causal.py, schema.py, lineage.py
├── causes/          # business.py (price, volume...), data.py (duplicating join, unit change...)
├── budget.py        # budgets forecast from the real history
├── difficulty.py    # curriculum presets
├── generator.py     # TaskGenerator ("real + perturbation" mode)
├── validation.py    # task checks
├── export.py        # varia-bench layout (DuckDB + graphs.json + JSONL)
└── cli.py           # varia-env generate
```

## Install

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). Shared models come from
[varia-common](https://github.com/aurelSteve77/varia-common) through a git source.

```bash
uv sync --all-groups
uv run pytest
```

Working on `varia-common` at the same time? Keep both clones side by side and run
`uv run --with-editable ../varia-common pytest`.

## Usage

```bash
uv run varia-env generate --warehouse ../varia-ingest/data/varia_public.duckdb \
    --view olist__orders_flat --months 2018-05 --months 2018-06 --n 60 --out bench/olist
```

Mix easy and hard tasks in one split with weighted, repeated `--level` options (default
`level_1`). Each level gets an exact quota of the `n` tasks (here 36 / 24), tasks are
interleaved and every seed is used once:

```bash
uv run varia-env generate --warehouse ../varia-ingest/data/varia_public.duckdb \
    --view olist__orders_flat --months 2018-05 --months 2018-06 --n 60 \
    --level level_1:0.6 --level level_2:0.4 --out bench/olist
```

`varia-eval run` then reports metrics overall and per difficulty level.

## Status

Generator v0 (phase 0): "real + perturbation" mode on `orders_flat` tables, causes price, volume,
duplicating join, unit change and controls, identifiability check, full warehouse per task
(`raw_sales`, `fct_sales`, `fct_budget`, dimensions, KPI view, decoys). In v0 the budget equals
each segment's actuals within ±2%: a seasonal-naive budget on Olist carries a −17% to −60% global
bias (2017 growth) that would drown any cause; it stays available for harder levels.

Level 2 (`--level level_2`) adds **offsetting distractors** (`causes/distractors.py`): a price move
between two categories inside one region, mirrored thinly across the other regions, so that every
region and category total is unchanged while its leaves outgrow the planted cause. Business causes
are then sized by impact (1.1-1.6% of the budget). Identifiability is checked top-down (roll-ups
per dimension, then the leaf at their intersection), and each task is kept only if its distractors
still mislead a flat scan of leaf effects. On Olist 2018-05..08 (40 tasks), the flat heuristic
scores 0% at level 2 (83% at level 1) while a roll-up drill-down solves 25 of the 26 business and
control tasks.

## Development

```bash
uv run ruff format . && uv run ruff check .
uv run mypy src
uv run pytest
```

## License

MIT
