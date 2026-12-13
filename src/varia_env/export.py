"""Write generated tasks to disk in the varia-bench layout, and optionally push to the Hub."""

from __future__ import annotations

from pathlib import Path

import duckdb
from varia_common.io import write_jsonl
from varia_common.task import TaskRecord

from varia_env.generator import GeneratedTask


def export_task(task: GeneratedTask, out_dir: Path, *, include_gold: bool) -> TaskRecord:
    """Write ``<out>/<task_id>/{warehouse.duckdb, graphs.json}`` and return the bench record."""
    task_dir = out_dir / task.spec.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    warehouse = task_dir / "warehouse.duckdb"
    with duckdb.connect(str(warehouse)) as con:
        con.register("orders_df", task.orders.to_arrow())
        con.execute("CREATE OR REPLACE TABLE fct_sales AS SELECT * FROM orders_df")
        # TODO: materialise every table of task.graphs.schema_ (dimensions, budget, decoys).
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
