from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest
from varia_common.io import read_jsonl
from varia_common.task import Difficulty, Period, TaskRecord

from varia_env.export import export_split
from varia_env.generator import TaskGenerator
from varia_env.graphs.causal import build_revenue_graph
from varia_env.validation import validate_gold


@pytest.fixture
def orders() -> pl.DataFrame:
    rows = []
    for day in range(1, 29):
        for region in ("North", "South"):
            for product in ("A", "B"):
                rows.append(
                    {
                        "order_id": f"{day}-{region}-{product}",
                        "order_date": date(2018, 3, day),
                        "region": region,
                        "product": product,
                        "quantity": 2.0,
                        "net_amount": 100.0,
                    }
                )
    return pl.DataFrame(rows)


def test_revenue_graph_has_one_segment_per_combination() -> None:
    graph = build_revenue_graph({"region": ["North", "South"], "product": ["A", "B"]})
    assert len(graph.node("revenue").children) == 4
    assert graph.path_to("price/South/B") == ["revenue", "revenue/South/B", "price/South/B"]


def test_generated_task_is_valid(orders: pl.DataFrame, tmp_path: Path) -> None:
    gen = TaskGenerator(orders, ["region", "product"], source_dataset="toy")
    period = Period(start=date(2018, 3, 1), end=date(2018, 3, 31))
    task = gen.generate(seed=7, period=period, difficulty=Difficulty())
    assert task.spec.actual_value < task.spec.budget_value
    assert task.gold.main_cause is not None
    assert task.gold.main_cause.impact == pytest.approx(task.spec.variance)
    assert all(c.passed for c in validate_gold(task.gold))
    driver = task.gold.main_cause.driver_node
    assert driver is not None
    task.graphs.drivers.node(driver)  # the planted cause is a node of the driver graph

    path = export_split([task], tmp_path, "train", include_gold=True)
    records = list(read_jsonl(path, TaskRecord))
    assert records[0].spec.task_id == task.spec.task_id
    assert (tmp_path / records[0].warehouse_path).exists()


def test_generation_is_deterministic(orders: pl.DataFrame) -> None:
    gen = TaskGenerator(orders, ["region", "product"], source_dataset="toy")
    period = Period(start=date(2018, 3, 1), end=date(2018, 3, 31))
    a = gen.generate(seed=3, period=period, difficulty=Difficulty())
    b = gen.generate(seed=3, period=period, difficulty=Difficulty())
    assert a.gold == b.gold
