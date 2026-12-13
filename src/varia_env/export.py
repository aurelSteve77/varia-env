"""Write generated tasks in the varia-bench layout and materialise each task's warehouse."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from varia_common.graphs import TableKind
from varia_common.io import write_jsonl
from varia_common.task import TaskRecord

from varia_env.generator import GeneratedTask


def _dim_frames(task: GeneratedTask) -> dict[str, pl.DataFrame]:
    frames = {}
    for dim in task.dims:
        members = sorted(map(str, task.lines[dim].unique().to_list()))
        prefix = dim[:3].upper()
        frames[dim] = pl.DataFrame(
            {f"{dim}_id": [f"{prefix}{i:03d}" for i in range(len(members))], f"{dim}_name": members}
        )
    return frames


def materialize(task: GeneratedTask, warehouse: Path) -> None:
    dims = task.dims
    dim_frames = _dim_frames(task)
    schema = task.graphs.schema_
    dim_tables = [t for t in schema.tables if t.kind is TableKind.DIMENSION]
    lines = task.lines
    for dim in dims:
        lines = lines.join(dim_frames[dim], left_on=dim, right_on=f"{dim}_name", how="left")
    raw = task.lines.filter(pl.col("in_raw")).select(
        "order_id",
        "order_date",
        *(pl.col(d).alias(f"{d}_name") for d in dims),
        "quantity",
        "amount",
        "unit",
    )
    fact = lines.filter(pl.col("in_fact")).select(
        "order_id",
        "order_date",
        *(f"{d}_id" for d in dims),
        "quantity",
        "net_amount",
        pl.lit(task.spec.currency).alias("currency"),
    )
    budget = task.budget
    for dim in dims:
        budget = budget.join(dim_frames[dim], left_on=dim, right_on=f"{dim}_name", how="left")
    budget = budget.select(
        pl.lit(task.spec.period.start).alias("month"),
        *(f"{d}_id" for d in dims),
        "budget_quantity",
        "budget_amount",
    )
    rng = np.random.default_rng(task.meta.seed)
    warehouse.parent.mkdir(parents=True, exist_ok=True)
    warehouse.unlink(missing_ok=True)
    with duckdb.connect(str(warehouse)) as con:
        for name, frame in {"raw_sales": raw, "fct_sales": fact, "fct_budget": budget}.items():
            con.register("frame", frame.to_arrow())
            con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame')
            con.unregister("frame")
        for dim, table in zip(dims, dim_tables, strict=True):
            con.register("frame", dim_frames[dim].to_arrow())
            con.execute(f'CREATE TABLE "{table.name}" AS SELECT * FROM frame')
            con.unregister("frame")
        con.execute(
            "CREATE VIEW kpi_revenue_monthly AS SELECT date_trunc('month', order_date) AS month, "
            "SUM(net_amount) AS revenue FROM fct_sales GROUP BY ALL"
        )
        for table in schema.tables:
            if table.kind is TableKind.DECOY:
                n = int(rng.integers(20, 200))
                decoy = pl.DataFrame(
                    {
                        "id": [f"x{i}" for i in range(n)],
                        "amount": rng.lognormal(5, 1, n).round(2),
                    }
                )
                con.register("frame", decoy.to_arrow())
                con.execute(f'CREATE TABLE "{table.name}" AS SELECT * FROM frame')
                con.unregister("frame")


def export_task(task: GeneratedTask, out_dir: Path, *, include_gold: bool) -> TaskRecord:
    """Write ``<out>/<task_id>/{warehouse.duckdb, graphs.json}`` and return the bench record."""
    task_dir = out_dir / task.spec.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    warehouse = task_dir / "warehouse.duckdb"
    materialize(task, warehouse)
    (task_dir / "graphs.json").write_text(
        task.graphs.model_dump_json(by_alias=True, indent=2), encoding="utf-8"
    )
    return TaskRecord(
        spec=task.spec,
        meta=task.meta,
        warehouse_path=str(warehouse.relative_to(out_dir)),
        graphs_path=str((task_dir / "graphs.json").relative_to(out_dir)),
        gold=task.gold if include_gold else None,
    )


def export_split(
    tasks: list[GeneratedTask], out_dir: Path, name: str, *, include_gold: bool
) -> Path:
    records = [export_task(t, out_dir, include_gold=include_gold) for t in tasks]
    path = out_dir / f"{name}.jsonl"
    write_jsonl(path, records)
    return path
