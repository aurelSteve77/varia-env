from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest
from varia_common.io import read_jsonl
from varia_common.task import Difficulty, TaskRecord
from varia_common.taxonomy import CauseType, Verdict

from varia_env.export import export_split
from varia_env.generator import TaskGenerator
from varia_env.graphs.causal import build_revenue_graph
from varia_env.validation import validate_gold

MONTH = date(2018, 3, 1)


@pytest.fixture(scope="module")
def orders() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    prices = {"A": 50.0, "B": 120.0, "C": 20.0}
    for day in range(1, 29):
        for region in ("North", "South", "East"):
            for product, price in prices.items():
                for k in range(int(rng.integers(8, 12))):
                    rows.append(
                        {
                            "order_id": f"{day}-{region}-{product}-{k}",
                            "order_date": date(2018, 3, day),
                            "region": region,
                            "product": product,
                            "quantity": 1.0,
                            "net_amount": price * float(rng.uniform(0.9, 1.1)),
                            "currency": "EUR",
                        }
                    )
    return pl.DataFrame(rows)


def test_revenue_graph_has_one_segment_per_combination() -> None:
    graph = build_revenue_graph({"region": ["North", "South"], "product": ["A", "B"]})
    assert len(graph.node("revenue").children) == 4
    assert graph.path_to("price/South/B") == ["revenue", "revenue/South/B", "price/South/B"]


@pytest.mark.parametrize(
    "cause",
    [
        CauseType.PRICE,
        CauseType.VOLUME,
        CauseType.DUPLICATING_JOIN,
        CauseType.UNIT_CHANGE,
        CauseType.NO_ANOMALY,
    ],
)
def test_each_cause_generates_valid_tasks(
    orders: pl.DataFrame, cause: CauseType, tmp_path: Path
) -> None:
    gen = TaskGenerator(
        orders, ["region", "product"], source_dataset="toy", cause_weights={cause: 1.0}
    )
    tasks = gen.generate_many([MONTH], 2, Difficulty(signal_to_noise=6.0))
    assert tasks, f"no identifiable task for {cause}"
    task = tasks[0]
    assert task.gold.verdict is cause.verdict
    assert all(c.passed for c in validate_gold(task.gold))
    main = task.gold.main_cause
    assert main is not None
    if cause is not CauseType.NO_ANOMALY:
        assert main.driver_node is not None
        if cause.verdict is Verdict.BUSINESS:
            task.graphs.drivers.node(main.driver_node)

    path = export_split(tasks, tmp_path, "train", include_gold=True)
    record = next(read_jsonl(path, TaskRecord))
    with duckdb.connect(str(tmp_path / record.warehouse_path), read_only=True) as con:
        fact_total = con.execute("SELECT SUM(net_amount) FROM fct_sales").fetchone()
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert fact_total is not None
    assert fact_total[0] == pytest.approx(record.spec.actual_value)
    assert {"raw_sales", "fct_sales", "fct_budget", "dim_region", "dim_product"} <= tables


def test_generation_is_deterministic(orders: pl.DataFrame) -> None:
    gen = TaskGenerator(orders, ["region", "product"], source_dataset="toy")
    a = gen.generate_many([MONTH], 3, Difficulty(signal_to_noise=6.0))
    b = gen.generate_many([MONTH], 3, Difficulty(signal_to_noise=6.0))
    assert [t.gold for t in a] == [t.gold for t in b]
