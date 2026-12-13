"""``varia-env`` command line."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import typer
from rich.console import Console
from varia_common.task import Period

from varia_env.difficulty import CURRICULUM
from varia_env.export import export_split
from varia_env.generator import TaskGenerator
from varia_env.validation import validate_gold

app = typer.Typer(help="Generate and validate Varia tasks.")
console = Console()


@app.command()
def generate(
    warehouse: Path = typer.Option(..., help="DuckDB warehouse built by varia-ingest."),
    view: str = typer.Option(..., help="View holding order-level data, e.g. olist__orders_flat."),
    dimensions: list[str] = typer.Option(..., help="Dimension columns, e.g. region."),
    n: int = typer.Option(10, help="Number of tasks."),
    level: str = typer.Option("level_1", help=f"One of {sorted(CURRICULUM)}."),
    month: str = typer.Option("2018-03", help="Target month, YYYY-MM."),
    out: Path = typer.Option(Path("bench"), help="Output directory."),
) -> None:
    """Generate ``n`` tasks in "real + perturbation" mode and keep the valid ones."""
    with duckdb.connect(str(warehouse), read_only=True) as con:
        base = con.execute(f"SELECT * FROM {view}").pl()  # type: ignore[attr-defined]
    year, mon = map(int, month.split("-"))
    start = date(year, mon, 1)
    end = date(year + mon // 12, mon % 12 + 1, 1)
    period = Period(start=start, end=date.fromordinal(end.toordinal() - 1))
    generator = TaskGenerator(base, dimensions, source_dataset=view.split("__")[0])
    kept = []
    for seed in range(n):
        task = generator.generate(seed, period, CURRICULUM[level])
        if all(check.passed for check in validate_gold(task.gold)):
            kept.append(task)
    path = export_split(kept, out, "train", include_gold=True)
    console.print(f"{len(kept)}/{n} valid tasks -> {path}")


if __name__ == "__main__":
    app()
