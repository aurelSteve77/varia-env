"""``varia-env`` command line."""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path

import duckdb
import typer
from rich.console import Console

from varia_env.difficulty import CURRICULUM
from varia_env.export import export_split
from varia_env.generator import TaskGenerator
from varia_env.validation import validate_gold

app = typer.Typer(help="Generate and validate Varia tasks.")


@app.callback()
def main() -> None:
    """Keep sub-commands explicit (``<cli> <command>``) even when there is only one."""


console = Console()


def _month(text: str) -> date:
    year, month = map(int, text.split("-"))
    return date(year, month, 1)


@app.command()
def generate(
    warehouse: Path = typer.Option(..., help="DuckDB warehouse built by varia-ingest."),
    view: str = typer.Option("olist__orders_flat", help="orders_flat view of one source."),
    dims: list[str] = typer.Option(["region", "category"], help="Dimension columns."),
    months: list[str] = typer.Option(["2018-05", "2018-06", "2018-07"], help="YYYY-MM."),
    n: int = typer.Option(50, help="Number of valid tasks to produce."),
    level: str = typer.Option("level_1", help=f"One of {sorted(CURRICULUM)}."),
    split: str = typer.Option("train", help="Output split name."),
    start_seed: int = typer.Option(0),
    out: Path = typer.Option(Path("bench"), help="Output directory."),
) -> None:
    """Generate ``n`` validated tasks in "real + perturbation" mode."""
    with duckdb.connect(str(warehouse), read_only=True) as con:
        base = con.sql(f"SELECT * FROM {view}").pl()
    generator = TaskGenerator(base, dims, source_dataset=view.split("__")[0])
    tasks = generator.generate_many(
        [_month(m) for m in months], n, CURRICULUM[level], start_seed=start_seed
    )
    valid = [t for t in tasks if all(c.passed for c in validate_gold(t.gold))]
    path = export_split(valid, out, split, include_gold=True)
    mix = Counter(t.extra["cause"] for t in valid)
    console.print(f"{len(valid)} valid tasks -> {path}")
    console.print(dict(mix))


if __name__ == "__main__":
    app()
