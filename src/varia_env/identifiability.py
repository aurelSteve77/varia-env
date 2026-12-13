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
