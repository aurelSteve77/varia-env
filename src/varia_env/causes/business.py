"""Business causes: the variance is real."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl
from varia_common.task import EvidenceKind, EvidenceRef
from varia_common.taxonomy import CauseType

from varia_env.causes.base import segment_id, segment_mask


@dataclass
class PriceEffect:
    """Average selling price of the segment moves by ``magnitude`` (e.g. -0.15)."""

    segment: dict[str, str]
    magnitude: float
    cause_type: CauseType = field(default=CauseType.PRICE)

    def apply(self, lines: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
        factor = 1 + self.magnitude
        mask = segment_mask(self.segment)
        return lines.with_columns(
            pl.when(mask).then(pl.col(c) * factor).otherwise(pl.col(c)).alias(c)
            for c in ("net_amount", "amount")
        )

    def driver_node(self) -> str:
        return f"price/{segment_id(self.segment)}"

    def evidence(self) -> list[EvidenceRef]:
        return [
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.net_amount"),
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.quantity"),
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_budget.budget_amount"),
            EvidenceRef(kind=EvidenceKind.DRIVER, ref=self.driver_node()),
        ]


@dataclass
class VolumeEffect:
    """Number of orders of the segment moves by ``magnitude`` (orders dropped or added)."""

    segment: dict[str, str]
    magnitude: float
    cause_type: CauseType = field(default=CauseType.VOLUME)

    def apply(self, lines: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
        mask = segment_mask(self.segment)
        inside, outside = lines.filter(mask), lines.filter(~mask)
        seed = int(rng.integers(2**31))
        if self.magnitude < 0:
            kept = inside.sample(fraction=1 + self.magnitude, seed=seed)
            return pl.concat([outside, kept])
        extra = inside.sample(fraction=self.magnitude, seed=seed, with_replacement=True)
        extra = extra.with_columns(
            (pl.col("order_id") + "-x" + pl.int_range(pl.len()).cast(pl.String)).alias("order_id")
        )
        return pl.concat([lines, extra])

    def driver_node(self) -> str:
        return f"volume/{segment_id(self.segment)}"

    def evidence(self) -> list[EvidenceRef]:
        return [
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.quantity"),
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_budget.budget_quantity"),
            EvidenceRef(kind=EvidenceKind.DRIVER, ref=self.driver_node()),
        ]


# TODO: MixEffect, SegmentChurn, FxEffect (real ECB shocks), ShiftedSeasonality (real Easter
# dates), Cannibalization.
