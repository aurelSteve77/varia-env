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
    --view olist__orders_flat --dimensions region --dimensions category --n 100
```

## Status

Scaffold. Phases 0 and 1 of the roadmap.

## Development

```bash
uv run ruff format . && uv run ruff check .
uv run mypy src
uv run pytest
```

## License

MIT
