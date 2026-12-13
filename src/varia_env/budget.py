"""Realistic budgets: a forecast made from the real history, so variances carry natural noise."""

from __future__ import annotations

import polars as pl


def seasonal_naive_budget(
    monthly: pl.DataFrame, *, keys: list[str], growth: float = 0.0
) -> pl.DataFrame:
    """Budget of month m = actual of month m-12, times (1 + growth), per segment.

    ``monthly`` must hold ``month`` (date), ``amount`` and the segment ``keys``.
    """
    return (
        monthly.with_columns(pl.col("month").dt.offset_by("12mo"))
        .with_columns((pl.col("amount") * (1 + growth)).alias("budget_amount"))
        .select("month", *keys, "budget_amount")
    )
