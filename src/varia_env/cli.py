"""``varia-env`` command line."""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path

import duckdb
import typer
from rich.console import Console
from varia_common.task import Difficulty

from varia_env.difficulty import CURRICULUM
from varia_env.export import export_split
from varia_env.generator import TaskGenerator
from varia_env.validation import validate_gold

app = typer.Typer(help="Generate and validate Varia tasks.")


@app.callback()
def main() -> None:
    """Keep sub-commands explicit (``<cli> <command>``) even when there is only one."""


console = Console()

LEVEL_HELP = (
    "Level, optionally weighted (level_1:0.6). Repeat to mix levels. "
    f"One of {', '.join(sorted(CURRICULUM))}."
)


def _month(text: str) -> date:
    year, month = map(int, text.split("-"))
    return date(year, month, 1)


def parse_levels(specs: list[str]) -> list[tuple[str, float]]:
    """``["level_1:0.6", "level_2:0.4"]`` -> ``[("level_1", 0.6), ("level_2", 0.4)]``.

    A level without a weight gets 1, so ``--level level_1 --level level_2`` is a 50/50 mix.
    """
    levels: list[tuple[str, float]] = []
    for spec in specs:
        name, _, weight = spec.partition(":")
        if name not in CURRICULUM:
            raise typer.BadParameter(
                f"unknown level {name!r}, expected one of {sorted(CURRICULUM)}"
            )
        try:
            value = float(weight) if weight else 1.0
        except ValueError as exc:
            raise typer.BadParameter(f"invalid weight in {spec!r}") from exc
        if value <= 0:
            raise typer.BadParameter(f"weight must be positive in {spec!r}")
        levels.append((name, value))
    if len({name for name, _ in levels}) != len(levels):
        raise typer.BadParameter("each level may appear only once")
    return levels


def level_name(difficulty: Difficulty) -> str:
    return next((k for k, v in CURRICULUM.items() if v == difficulty), "custom")


@app.command()
def generate(
    warehouse: Path = typer.Option(..., help="DuckDB warehouse built by varia-ingest."),
    view: str = typer.Option("olist__orders_flat", help="orders_flat view of one source."),
    dims: list[str] = typer.Option(["region", "category"], help="Dimension columns."),
    months: list[str] = typer.Option(["2018-05", "2018-06", "2018-07"], help="YYYY-MM."),
    n: int = typer.Option(50, help="Number of valid tasks to produce."),
    level: list[str] = typer.Option(
        ["level_1"],
        help=LEVEL_HELP,
    ),
    split: str = typer.Option("train", help="Output split name."),
    start_seed: int = typer.Option(0),
    out: Path = typer.Option(Path("bench"), help="Output directory."),
) -> None:
    """Generate ``n`` validated tasks in "real + perturbation" mode."""
    with duckdb.connect(str(warehouse), read_only=True) as con:
        base = con.sql(f"SELECT * FROM {view}").pl()
    levels = parse_levels(level)
    generator = TaskGenerator(base, dims, source_dataset=view.split("__")[0])
    tasks = generator.generate_many(
        [_month(m) for m in months],
        n,
        [(CURRICULUM[name], weight) for name, weight in levels],
        start_seed=start_seed,
    )
    valid = [t for t in tasks if all(c.passed for c in validate_gold(t.gold))]
    path = export_split(valid, out, split, include_gold=True)
    console.print(f"{len(valid)} valid tasks -> {path}")
    for name, _ in levels:
        mix = Counter(t.extra["cause"] for t in valid if level_name(t.meta.difficulty) == name)
        console.print(f"{name}: {sum(mix.values())} tasks {dict(sorted(mix.items()))}")


if __name__ == "__main__":
    app()
