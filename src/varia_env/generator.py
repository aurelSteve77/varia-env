"""Task generator: one seeded draw gives the data, the three graphs and the ground truth."""

from __future__ import annotations

import random
from dataclasses import dataclass

import polars as pl
from varia_common.graphs import TaskGraphs
from varia_common.task import (
    Difficulty,
    GenerationMode,
    GoldAnswer,
    Period,
    Split,
    TaskMeta,
    TaskSpec,
)
from varia_common.taxonomy import Verdict

from varia_env import GENERATOR_VERSION
from varia_env.causes import PlantedCause, PriceEffect, gold_cause
from varia_env.graphs.causal import build_revenue_graph
from varia_env.graphs.lineage import build_revenue_lineage
from varia_env.graphs.schema import build_star_schema


@dataclass
class GeneratedTask:
    spec: TaskSpec
    meta: TaskMeta
    graphs: TaskGraphs
    gold: GoldAnswer
    orders: pl.DataFrame
    """Perturbed order-level actuals, written to the task's DuckDB warehouse by ``export``."""


class TaskGenerator:
    """Generate tasks in "real + perturbation" mode from a base order table.

    ``base_orders`` comes from varia-ingest (Olist, Online Retail II) and must hold
    ``order_date``, ``net_amount``, ``quantity`` and one column per dimension.
    """

    def __init__(
        self,
        base_orders: pl.DataFrame,
        dimensions: list[str],
        *,
        source_dataset: str,
        split: Split = Split.TRAIN,
    ) -> None:
        self.base = base_orders
        self.dimensions = dimensions
        self.source_dataset = source_dataset
        self.split = split

    def _pick_cause(self, rng: random.Random, period: pl.DataFrame) -> PlantedCause:
        # TODO: sample the cause type from the taxonomy (balanced), magnitudes from the
        # calibrated priors, and add distractors according to the difficulty.
        # A segment fixes every dimension so that it maps to one node of the driver graph.
        segment = {
            dim: str(rng.choice(period[dim].unique().sort().to_list())) for dim in self.dimensions
        }
        return PriceEffect(segment=segment, magnitude=-rng.uniform(0.05, 0.15))

    def generate(self, seed: int, period: Period, difficulty: Difficulty) -> GeneratedTask:
        rng = random.Random(seed)
        in_period = self.base.filter(
            pl.col("order_date").is_between(period.start, period.end, closed="both")
        )
        cause = self._pick_cause(rng, in_period)
        perturbed = cause.apply(in_period)
        gold_main = gold_cause(cause, in_period, perturbed)

        members = {d: sorted(map(str, in_period[d].unique().to_list())) for d in self.dimensions}
        graphs = TaskGraphs(
            drivers=build_revenue_graph(members),
            schema_=build_star_schema(
                self.dimensions,
                n_decoys=max(0, difficulty.n_tables - len(self.dimensions) - 2),
                obfuscation=difficulty.name_obfuscation,
                seed=seed,
            ),
            lineage=build_revenue_lineage(),
        )
        task_id = f"{self.source_dataset}-{seed:08d}"
        # TODO: budget from seasonal_naive_budget on the real history instead of the
        # unperturbed actuals.
        budget = float(in_period["net_amount"].sum())
        actual = float(perturbed["net_amount"].sum())
        spec = TaskSpec(
            task_id=task_id,
            question=(
                f"Revenue for {period.start:%B %Y} is {abs(actual / budget - 1):.1%} "
                f"{'below' if actual < budget else 'above'} budget. Explain the variance."
            ),
            kpi="revenue",
            period=period,
            budget_value=budget,
            actual_value=actual,
        )
        gold = GoldAnswer(
            task_id=task_id,
            verdict=Verdict.BUSINESS if cause.driver_node() else Verdict.DATA,
            causes=(gold_main,),
            evidence_path=tuple(cause.evidence()),
        )
        meta = TaskMeta(
            seed=seed,
            split=self.split,
            mode=GenerationMode.REAL_PLUS_PERTURBATION,
            difficulty=difficulty,
            source_dataset=self.source_dataset,
            generator_version=GENERATOR_VERSION,
        )
        return GeneratedTask(spec=spec, meta=meta, graphs=graphs, gold=gold, orders=perturbed)
