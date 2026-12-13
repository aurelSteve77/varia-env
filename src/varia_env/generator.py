"""Task generator, "real + perturbation" mode.

One seeded draw takes one month of real order lines, builds a budget, plants one cause (or none
for control tasks), checks that the cause is identifiable, and returns the task with its three
graphs and its hidden ground truth.
"""

from __future__ import annotations

import calendar
import random
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl
from varia_common.graphs import TaskGraphs
from varia_common.task import (
    Difficulty,
    EvidenceKind,
    EvidenceRef,
    GenerationMode,
    GoldAnswer,
    GoldCause,
    Period,
    Split,
    TaskMeta,
    TaskSpec,
)
from varia_common.taxonomy import CauseType, Verdict

from varia_env import GENERATOR_VERSION
from varia_env.budget import noisy_actual_budget, segment_totals
from varia_env.causes import DuplicatingJoin, PlantedCause, PriceEffect, UnitChange, VolumeEffect
from varia_env.causes.base import gold_cause, segment_id
from varia_env.graphs.causal import build_revenue_graph
from varia_env.graphs.lineage import build_revenue_lineage
from varia_env.graphs.schema import build_star_schema, dimension_table_name
from varia_env.identifiability import Identifiability, measure

DEFAULT_CAUSE_WEIGHTS: dict[CauseType, float] = {
    CauseType.PRICE: 0.30,
    CauseType.VOLUME: 0.30,
    CauseType.DUPLICATING_JOIN: 0.15,
    CauseType.UNIT_CHANGE: 0.10,
    CauseType.NO_ANOMALY: 0.15,
}
"""Cause types available in v0 and how often they are drawn."""

EXPECTED_SIGNATURE = {
    CauseType.PRICE: "price",
    CauseType.VOLUME: "volume",
    CauseType.DUPLICATING_JOIN: "volume",
    CauseType.UNIT_CHANGE: "price",
}
"""Effect through which each cause shows up in a price / volume decomposition."""

MIN_SEGMENT_SHARE = 0.03
MIN_MARGIN = 1.5
MIN_IMPACT_SHARE = 0.01
CONTROL_MAX_EFFECT_SHARE = 0.01


@dataclass
class GeneratedTask:
    spec: TaskSpec
    meta: TaskMeta
    graphs: TaskGraphs
    gold: GoldAnswer
    dims: list[str]
    lines: pl.DataFrame
    """Order lines of the month, with ``in_raw`` / ``in_fact`` flags (see ``causes.base``)."""
    budget: pl.DataFrame
    """Budget per segment: ``dims``, ``budget_quantity``, ``budget_amount``."""
    identifiability: Identifiability
    extra: dict[str, str] = field(default_factory=dict)


def month_period(month: date) -> Period:
    last = calendar.monthrange(month.year, month.month)[1]
    return Period(start=month.replace(day=1), end=month.replace(day=last))


def _oracle_sql(cause_type: CauseType, dims: list[str], dim_tables: dict[str, str]) -> str:
    if cause_type is CauseType.DUPLICATING_JOIN:
        return (
            "SELECT order_id, COUNT(*) AS n FROM fct_sales GROUP BY order_id "
            "HAVING COUNT(*) > 1 ORDER BY n DESC"
        )
    if cause_type is CauseType.UNIT_CHANGE:
        names = ", ".join(f"{d}_name" for d in dims)
        return f"SELECT unit, {names}, COUNT(*) AS n FROM raw_sales GROUP BY ALL ORDER BY n"
    joins = " ".join(f"JOIN {dim_tables[d]} USING ({d}_id)" for d in dims)
    names = ", ".join(f"{d}_name" for d in dims)
    return (
        f"WITH a AS (SELECT {names}, SUM(quantity) AS q, SUM(net_amount) AS amt "
        f"FROM fct_sales {joins} GROUP BY ALL), "
        f"b AS (SELECT {names}, SUM(budget_quantity) AS bq, SUM(budget_amount) AS bamt "
        f"FROM fct_budget {joins} GROUP BY ALL) "
        f"SELECT *, (amt / q - bamt / bq) * q AS price_effect, (q - bq) * bamt / bq AS "
        f"volume_effect FROM a JOIN b USING ({names}) "
        "ORDER BY GREATEST(ABS(price_effect), ABS(volume_effect)) DESC LIMIT 5"
    )


class TaskGenerator:
    """``base_orders`` is an ``orders_flat`` table from varia-ingest: ``order_id``,
    ``order_date``, ``quantity``, ``net_amount``, ``currency`` and one column per dimension."""

    def __init__(
        self,
        base_orders: pl.DataFrame,
        dims: list[str],
        *,
        source_dataset: str,
        split: Split = Split.TRAIN,
        cause_weights: dict[CauseType, float] | None = None,
    ) -> None:
        self.base = base_orders
        self.dims = dims
        self.source_dataset = source_dataset
        self.split = split
        self.cause_weights = cause_weights or DEFAULT_CAUSE_WEIGHTS

    def _lines(self, period: Period) -> pl.DataFrame:
        month = self.base.filter(
            pl.col("order_date").is_between(period.start, period.end, closed="both")
        )
        return month.select(
            "order_id",
            "order_date",
            *self.dims,
            pl.col("quantity").cast(pl.Float64),
            pl.col("net_amount").cast(pl.Float64),
            pl.col("net_amount").cast(pl.Float64).alias("amount"),
            pl.col("currency").alias("unit"),
            pl.lit(True).alias("in_raw"),
            pl.lit(True).alias("in_fact"),
        )

    def _draw_cause(
        self, cause_type: CauseType, segment: dict[str, str], rng: np.random.Generator
    ) -> PlantedCause | None:
        sign = -1.0 if rng.random() < 0.75 else 1.0
        match cause_type:
            case CauseType.PRICE:
                return PriceEffect(segment, sign * float(rng.uniform(0.12, 0.30)))
            case CauseType.VOLUME:
                return VolumeEffect(segment, sign * float(rng.uniform(0.15, 0.35)))
            case CauseType.DUPLICATING_JOIN:
                return DuplicatingJoin(segment, float(rng.uniform(0.15, 0.40)))
            case CauseType.UNIT_CHANGE:
                return UnitChange(segment)
            case _:
                return None

    def generate(self, seed: int, month: date, difficulty: Difficulty) -> GeneratedTask | None:
        """Return a task, or ``None`` when the draw is not identifiable (try another seed)."""
        rng = np.random.default_rng(seed)
        period = month_period(month)
        lines = self._lines(period)
        if lines.is_empty():
            return None
        currency = str(lines["unit"][0])
        before = segment_totals(lines, self.dims)
        sigma = 0.06 / difficulty.signal_to_noise
        budget = noisy_actual_budget(before, sigma=sigma, rng=rng)
        level = 1 + float(rng.normal(0.0, sigma / 4))
        budget = budget.with_columns(pl.col("budget_amount") * level)

        types = list(self.cause_weights)
        weights = np.array([self.cause_weights[t] for t in types])
        cause_type = types[int(rng.choice(len(types), p=weights / weights.sum()))]
        share = before.with_columns((pl.col("amount") / pl.col("amount").sum()).alias("share"))
        candidates = share.filter(pl.col("share") >= MIN_SEGMENT_SHARE)
        row = candidates.row(int(rng.integers(candidates.height)), named=True)
        segment = {d: str(row[d]) for d in self.dims}
        cause = self._draw_cause(cause_type, segment, rng)

        perturbed = cause.apply(lines, rng) if cause else lines
        actual = segment_totals(perturbed.filter(pl.col("in_fact")), self.dims)
        ident = measure(budget, actual, self.dims)
        total = ident.budget_total
        if cause is None:
            if abs(ident.top_effect) >= CONTROL_MAX_EFFECT_SHARE * total:
                return None
        else:
            expected = (EXPECTED_SIGNATURE[cause_type], *segment.values())
            if (
                ident.top_key != expected
                or ident.margin < MIN_MARGIN
                or abs(ident.top_effect) < MIN_IMPACT_SHARE * total
            ):
                return None

        members = {d: sorted(map(str, lines[d].unique().to_list())) for d in self.dims}
        n_core = len(self.dims) + 4  # dims + raw_sales, fct_sales, fct_budget, KPI view
        graphs = TaskGraphs(
            drivers=build_revenue_graph(members),
            schema_=build_star_schema(
                self.dims,
                n_decoys=max(0, difficulty.n_tables - n_core),
                obfuscation=difficulty.name_obfuscation,
                seed=seed,
            ),
            lineage=build_revenue_lineage(),
        )
        dim_tables = {
            d: dimension_table_name(d, difficulty.name_obfuscation, seed) for d in self.dims
        }
        task_id = f"{self.source_dataset}-{month:%Y%m}-{seed:06d}"
        actual_total = float(actual["amount"].sum())
        pct = actual_total / total - 1
        spec = TaskSpec(
            task_id=task_id,
            question=(
                f"Revenue for {month:%B %Y} is {abs(pct):.1%} {'below' if pct < 0 else 'above'} "
                f"budget ({currency} {actual_total:,.0f} actual vs {currency} {total:,.0f} "
                "budget). Explain the variance."
            ),
            kpi="revenue",
            period=period,
            currency=currency,
            budget_value=total,
            actual_value=actual_total,
        )
        if cause is None:
            gold = GoldAnswer(
                task_id=task_id,
                verdict=Verdict.NONE,
                causes=(GoldCause(cause_type=CauseType.NO_ANOMALY, driver_node=None, impact=0.0),),
                evidence_path=(
                    EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.net_amount"),
                    EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_budget.budget_amount"),
                    EvidenceRef(kind=EvidenceKind.DRIVER, ref="revenue"),
                ),
            )
        else:
            gold = GoldAnswer(
                task_id=task_id,
                verdict=cause_type.verdict,
                causes=(gold_cause(cause, lines, perturbed),),
                evidence_path=tuple(cause.evidence()),
                oracle_sql=_oracle_sql(cause_type, self.dims, dim_tables),
            )
        meta = TaskMeta(
            seed=seed,
            split=self.split,
            mode=GenerationMode.REAL_PLUS_PERTURBATION,
            difficulty=difficulty,
            source_dataset=self.source_dataset,
            generator_version=GENERATOR_VERSION,
        )
        return GeneratedTask(
            spec=spec,
            meta=meta,
            graphs=graphs,
            gold=gold,
            dims=self.dims,
            lines=perturbed,
            budget=budget,
            identifiability=ident,
            extra={"segment": segment_id(segment), "cause": cause_type.value},
        )

    def generate_many(
        self, months: list[date], n: int, difficulty: Difficulty, *, start_seed: int = 0
    ) -> list[GeneratedTask]:
        """Draw seeds until ``n`` identifiable tasks are found (months cycled at random)."""
        picker = random.Random(start_seed)
        tasks: list[GeneratedTask] = []
        seed = start_seed
        while len(tasks) < n and seed < start_seed + 50 * n:
            task = self.generate(seed, picker.choice(months), difficulty)
            if task is not None:
                tasks.append(task)
            seed += 1
        return tasks
