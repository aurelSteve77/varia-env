"""Is the planted cause visible above the natural noise?

Price and volume effects are computed per segment between budget and (perturbed) actuals:

    price effect  = (P_actual - P_budget) x Q_actual
    volume effect = (Q_actual - Q_budget) x P_budget
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl


def effects(budget: pl.DataFrame, actual: pl.DataFrame, dims: list[str]) -> pl.DataFrame:
    """One row per (segment, effect) with columns ``dims``, ``effect`` and ``value``."""
    j = budget.join(actual, on=dims, how="full", coalesce=True).fill_null(0.0)
    j = j.with_columns(
        (pl.col("budget_amount") / pl.col("budget_quantity")).fill_nan(0.0).alias("p_b"),
        (pl.col("amount") / pl.col("quantity")).fill_nan(0.0).alias("p_a"),
    )
    price = j.select(
        *dims,
        pl.lit("price").alias("effect"),
        ((pl.col("p_a") - pl.col("p_b")) * pl.col("quantity")).alias("value"),
    )
    volume = j.select(
        *dims,
        pl.lit("volume").alias("effect"),
        ((pl.col("quantity") - pl.col("budget_quantity")) * pl.col("p_b")).alias("value"),
    )
    return pl.concat([price, volume]).with_columns(pl.col("value").fill_nan(0.0))


@dataclass(frozen=True)
class Identifiability:
    variance: float
    budget_total: float
    top_effect: float
    second_effect: float
    top_key: tuple[str, ...]

    @property
    def variance_pct(self) -> float:
        return self.variance / self.budget_total

    @property
    def margin(self) -> float:
        return abs(self.top_effect) / max(abs(self.second_effect), 1e-9)


def measure(budget: pl.DataFrame, actual: pl.DataFrame, dims: list[str]) -> Identifiability:
    eff = effects(budget, actual, dims).with_columns(pl.col("value").abs().alias("abs"))
    ranked = eff.sort("abs", descending=True)
    top, second = ranked.row(0, named=True), ranked.row(1, named=True)
    budget_total = float(budget["budget_amount"].sum())
    return Identifiability(
        variance=float(actual["amount"].sum()) - budget_total,
        budget_total=budget_total,
        top_effect=float(top["value"]),
        second_effect=float(second["value"]),
        top_key=(str(top["effect"]), *(str(top[d]) for d in dims)),
    )


def rollup_variance(budget: pl.DataFrame, actual: pl.DataFrame, dim: str) -> pl.DataFrame:
    """Revenue variance (actual - budget) per member of ``dim``, largest in absolute value first."""
    b = budget.group_by(dim).agg(pl.col("budget_amount").sum())
    a = actual.group_by(dim).agg(pl.col("amount").sum())
    return (
        b.join(a, on=dim, how="full", coalesce=True)
        .fill_null(0.0)
        .select(dim, (pl.col("amount") - pl.col("budget_amount")).alias("variance"))
        .with_columns(pl.col("variance").abs().alias("abs"))
        .sort(["abs", dim], descending=[True, False])
    )


@dataclass(frozen=True)
class DrillDown:
    """What an analyst sees going top-down: roll-ups per dimension, then one leaf."""

    budget_total: float
    rollup_top: dict[str, str]
    """Member with the largest variance, per dimension."""
    rollup_margin: dict[str, float]
    """Largest over second-largest variance, per dimension."""
    rollup_max_share: float
    """Largest roll-up variance over the budget total, all dimensions together."""
    leaf_effects: dict[tuple[str, ...], dict[str, float]]
    """Price and volume effect of every leaf, keyed by segment values."""

    def leaf_signature(self, segment: dict[str, str]) -> tuple[str, float, float]:
        """(dominant effect, its value, margin over the other effect) at one leaf."""
        eff = self.leaf_effects.get(tuple(segment.values()), {"price": 0.0, "volume": 0.0})
        kind = max(eff, key=lambda k: abs(eff[k]))
        other = min(eff, key=lambda k: abs(eff[k]))
        return kind, eff[kind], abs(eff[kind]) / max(abs(eff[other]), 1e-9)


def drill_down(budget: pl.DataFrame, actual: pl.DataFrame, dims: list[str]) -> DrillDown:
    budget_total = float(budget["budget_amount"].sum())
    top: dict[str, str] = {}
    margin: dict[str, float] = {}
    max_abs = 0.0
    for dim in dims:
        ranked = rollup_variance(budget, actual, dim)
        first = ranked.row(0, named=True)
        second = abs(float(ranked["variance"][1])) if ranked.height > 1 else 0.0
        top[dim] = str(first[dim])
        margin[dim] = abs(float(first["variance"])) / max(second, 1e-9)
        max_abs = max(max_abs, abs(float(first["variance"])))
    leaves: dict[tuple[str, ...], dict[str, float]] = {}
    for row in effects(budget, actual, dims).iter_rows(named=True):
        key = tuple(str(row[d]) for d in dims)
        leaves.setdefault(key, {})[str(row["effect"])] = float(row["value"])
    return DrillDown(budget_total, top, margin, max_abs / budget_total, leaves)
