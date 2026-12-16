"""Distractors: real leaf-level moves that do not explain the KPI variance.

An ``OffsettingShift`` moves revenue between two members ``c1`` and ``c2`` of the second
dimension inside one member ``row`` of the first (e.g. +X on Southeast/auto, -X on
Southeast/toys, through prices), and mirrors that move thinly across the other members of the
first dimension (-x_r on r/auto, +x_r on r/toys, with sum x_r = X). Every first-dimension total
and every second-dimension total is unchanged, so the shift is invisible in any one-dimensional
roll-up and leaves the KPI untouched, yet its two main leaves can show a larger effect than the
planted cause. A flat scan of leaf effects falls for it; a top-down drill-down (roll-ups first,
then the leaf at the intersection) does not.

The thin mirror matters on real data: revenue is concentrated in one region, and a symmetric
2 x 2 block would need equally large cells in a second region.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl

from varia_env.budget import segment_totals
from varia_env.causes.base import segment_mask

MAX_PRICE_MOVE = 0.5
"""Largest relative price move a distractor may impose on one leaf."""


@dataclass(frozen=True)
class OffsettingShift:
    dims: tuple[str, str]
    row: str
    """Member of ``dims[0]`` holding the main move."""
    cols: tuple[str, str]
    """Members of ``dims[1]``: ``cols[0]`` gains ``amount``, ``cols[1]`` loses it, in ``row``."""
    amount: float
    """Signed revenue moved on each main leaf."""
    mirror: tuple[tuple[str, float], ...]
    """(other member of ``dims[0]``, its share of the opposite move); shares sum to ``amount``."""

    def cells(self) -> list[tuple[dict[str, str], float]]:
        """Every leaf segment touched and its signed revenue change."""
        d0, d1 = self.dims
        c1, c2 = self.cols
        moves = [({d0: self.row, d1: c1}, self.amount), ({d0: self.row, d1: c2}, -self.amount)]
        for member, share in self.mirror:
            moves += [({d0: member, d1: c1}, -share), ({d0: member, d1: c2}, share)]
        return moves

    def apply(self, lines: pl.DataFrame) -> pl.DataFrame:
        """Scale the amounts of each cell so that its fact revenue moves by exactly its change."""
        for segment, delta in self.cells():
            mask = segment_mask(segment)
            revenue = math.fsum(lines.filter(mask & pl.col("in_fact"))["net_amount"].to_list())
            factor = 1 + delta / revenue
            lines = lines.with_columns(
                pl.when(mask).then(pl.col(c) * factor).otherwise(pl.col(c)).alias(c)
                for c in ("net_amount", "amount")
            )
        return lines


def draw_offsetting_shift(
    lines: pl.DataFrame,
    dims: list[str],
    *,
    target: float,
    floor: float,
    avoid: dict[str, str] | None,
    rng: np.random.Generator,
    attempts: int = 50,
) -> OffsettingShift | None:
    """Pick a shift whose main move reaches ``target`` (absolute value).

    No leaf may move by more than ``MAX_PRICE_MOVE`` of its revenue, and the shift never touches
    the second-dimension member of the ``avoid`` segment (the planted cause), so the cause's
    leaf and its roll-ups stay as they are. When no draw reaches ``target``, the largest
    feasible move is kept if it is at least ``floor``; otherwise ``None``.
    """
    if len(dims) != 2:
        raise ValueError("offsetting shifts need exactly two dimensions")
    d0, d1 = dims
    revenue = segment_totals(lines.filter(pl.col("in_fact")), [d0, d1])
    cell = {(str(r[d0]), str(r[d1])): float(r["amount"]) for r in revenue.iter_rows(named=True)}
    rows = sorted({k[0] for k in cell})
    cols = sorted({k[1] for k in cell} - ({avoid[d1]} if avoid else set()))
    if len(rows) < 2 or len(cols) < 2:
        return None
    sign = 1.0 if rng.random() < 0.5 else -1.0
    best: tuple[float, str, tuple[str, str], dict[str, float]] | None = None
    for _ in range(attempts):
        row = str(rng.choice(rows))
        c1, c2 = (str(x) for x in rng.choice(cols, 2, replace=False))
        main = MAX_PRICE_MOVE * min(cell.get((row, c1), 0.0), cell.get((row, c2), 0.0))
        weights = {
            r: MAX_PRICE_MOVE * min(cell.get((r, c1), 0.0), cell.get((r, c2), 0.0))
            for r in rows
            if r != row
        }
        weights = {r: w for r, w in weights.items() if w > 0}
        capacity = min(main, math.fsum(weights.values()))
        if best is None or capacity > best[0]:
            best = (capacity, row, (c1, c2), weights)
        if capacity >= target:
            break
    if best is None:
        return None
    capacity, row, pair, weights = best
    amount = min(target, capacity)
    if amount < floor or amount <= 0:
        return None
    total = math.fsum(weights.values())
    mirror = tuple((r, sign * amount * w / total) for r, w in sorted(weights.items()))
    return OffsettingShift((d0, d1), row, pair, sign * amount, mirror)
