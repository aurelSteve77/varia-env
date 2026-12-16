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

from varia_env.budget import segment_totals
from varia_env.causes.distractors import OffsettingShift
from varia_env.export import export_split
from varia_env.generator import TaskGenerator, level_quotas
from varia_env.graphs.causal import build_revenue_graph
from varia_env.identifiability import rollup_variance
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


LEVEL_2_TOY = Difficulty(signal_to_noise=6.0, n_distractors=2)


def test_offsetting_shift_is_invisible_in_rollups(orders: pl.DataFrame) -> None:
    lines = orders.with_columns(
        pl.col("net_amount").alias("amount"),
        pl.lit("EUR").alias("unit"),
        pl.lit(True).alias("in_raw"),
        pl.lit(True).alias("in_fact"),
    )
    shift = OffsettingShift(
        ("region", "product"), "North", ("A", "B"), 1000.0, (("South", 600.0), ("East", 400.0))
    )
    moved = shift.apply(lines)
    before = segment_totals(lines, ["region", "product"])
    after = segment_totals(moved, ["region", "product"])
    leaf = before.join(after, on=["region", "product"], suffix="_after")
    delta = {
        (r["region"], r["product"]): r["amount_after"] - r["amount"]
        for r in leaf.iter_rows(named=True)
    }
    assert delta[("North", "A")] == pytest.approx(1000.0)
    assert delta[("North", "B")] == pytest.approx(-1000.0)
    assert delta[("South", "A")] == pytest.approx(-600.0)
    assert delta[("East", "B")] == pytest.approx(400.0)
    assert delta[("East", "C")] == pytest.approx(0.0)
    budget = before.rename({"amount": "budget_amount"})
    for dim in ("region", "product"):
        variance = rollup_variance(budget, after, dim)["variance"].abs().max()
        assert variance == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    "cause",
    [CauseType.PRICE, CauseType.VOLUME, CauseType.DUPLICATING_JOIN, CauseType.NO_ANOMALY],
)
def test_distractors_beat_the_cause_at_leaf_level(orders: pl.DataFrame, cause: CauseType) -> None:
    gen = TaskGenerator(
        orders, ["region", "product"], source_dataset="toy", cause_weights={cause: 1.0}
    )
    tasks = gen.generate_many([MONTH], 2, LEVEL_2_TOY)
    assert tasks, f"no identifiable level 2 task for {cause}"
    for task in tasks:
        assert len(task.distractors) == 2
        assert all(c.passed for c in validate_gold(task.gold))
        main = task.gold.main_cause
        assert main is not None
        if cause is CauseType.NO_ANOMALY:
            # The largest leaf effect exceeds the 1% noise threshold of a flat scan...
            assert abs(task.identifiability.top_effect) >= 0.01 * task.spec.budget_value
        elif cause.verdict is Verdict.BUSINESS:
            # ...and for business causes it is a distractor leaf, not the planted one.
            planted = (main.driver_node or "").split("/")
            assert list(task.identifiability.top_key) != planted


def test_generation_with_distractors_is_deterministic(orders: pl.DataFrame) -> None:
    gen = TaskGenerator(orders, ["region", "product"], source_dataset="toy")
    a = gen.generate_many([MONTH], 3, LEVEL_2_TOY)
    b = gen.generate_many([MONTH], 3, LEVEL_2_TOY)
    assert [t.gold for t in a] == [t.gold for t in b]
    assert [t.distractors for t in a] == [t.distractors for t in b]
    assert all(x.lines.equals(y.lines) for x, y in zip(a, b, strict=True))


def test_level_quotas_sum_to_n() -> None:
    assert level_quotas([0.6, 0.4], 10) == [6, 4]
    assert level_quotas([1.0, 1.0, 1.0], 10) == [4, 3, 3]
    assert sum(level_quotas([0.15, 0.85], 7)) == 7
    with pytest.raises(ValueError):
        level_quotas([0.0, 0.0], 5)


def test_level_mix_fills_each_quota(orders: pl.DataFrame) -> None:
    easy = Difficulty(signal_to_noise=6.0)
    gen = TaskGenerator(orders, ["region", "product"], source_dataset="toy")
    tasks = gen.generate_many([MONTH], 6, [(easy, 0.5), (LEVEL_2_TOY, 0.5)])
    assert len(tasks) == 6
    levels = [t.meta.difficulty for t in tasks]
    assert levels.count(easy) == 3
    assert levels.count(LEVEL_2_TOY) == 3
    assert len({t.spec.task_id for t in tasks}) == 6
    # Replay: each task comes back from its seed, month and recorded difficulty.
    for task in tasks:
        again = gen.generate(task.meta.seed, task.spec.period.start, task.meta.difficulty)
        assert again is not None and again.gold == task.gold


def test_single_level_mix_matches_plain_level(orders: pl.DataFrame) -> None:
    gen = TaskGenerator(orders, ["region", "product"], source_dataset="toy")
    plain = gen.generate_many([MONTH], 3, Difficulty(signal_to_noise=6.0))
    mixed = gen.generate_many([MONTH], 3, [(Difficulty(signal_to_noise=6.0), 1.0)])
    assert [t.gold for t in plain] == [t.gold for t in mixed]
