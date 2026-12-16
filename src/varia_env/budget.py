"""Budgets at segment x month level.

Two modes:

- ``noisy_actual_budget`` (v0 default): the budget equals the unperturbed actuals of each segment
  up to a small noise, as if built by a good planning team. Natural noise stays controlled, so a
  planted cause is identifiable.
- ``seasonal_naive_budget``: actuals of the same month last year. On fast-growing real data
  (Olist) it carries a large global bias, so it is kept for harder difficulty levels.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl


def segment_totals(orders: pl.DataFrame, dims: list[str]) -> pl.DataFrame:
    """Quantity and amount per segment, sorted so that seeded draws are reproducible.

    Sums are exact (``math.fsum``): a multithreaded ``group_by().sum()`` adds floats in a
    varying order, so its last bits change between runs and break byte-level replay.
    """
    schema = {d: orders.schema[d] for d in dims} | {"quantity": pl.Float64, "amount": pl.Float64}
    rows = [
        {
            **dict(zip(dims, key, strict=True)),
            "quantity": math.fsum(part["quantity"].to_list()),
            "amount": math.fsum(part["net_amount"].to_list()),
        }
        for key, part in orders.partition_by(dims, as_dict=True, maintain_order=True).items()
    ]
    return pl.DataFrame(rows, schema=schema, orient="row").sort(dims)


def noisy_actual_budget(
    segments: pl.DataFrame, *, sigma: float, rng: np.random.Generator
) -> pl.DataFrame:
    """Budget quantity and amount per segment, each within ``sigma`` of the actuals."""
    n = segments.height
    q_noise = rng.normal(0.0, sigma / np.sqrt(2), n)
    p_noise = rng.normal(0.0, sigma / np.sqrt(2), n)
    return segments.with_columns(
        (pl.col("quantity") * (1 + pl.Series(q_noise))).alias("budget_quantity"),
        (pl.col("amount") * (1 + pl.Series(q_noise)) * (1 + pl.Series(p_noise))).alias(
            "budget_amount"
        ),
    ).drop("quantity", "amount")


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
