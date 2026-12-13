"""Business causes: the variance is real."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
from varia_common.task import EvidenceKind, EvidenceRef
from varia_common.taxonomy import CauseType


def _segment_id(segment: dict[str, str]) -> str:
    return "/".join(segment.values())


@dataclass
class PriceEffect:
    segment: dict[str, str]
    magnitude: float
    cause_type: CauseType = CauseType.PRICE

    def apply(self, orders: pl.DataFrame) -> pl.DataFrame:
        mask = pl.all_horizontal(pl.col(c) == v for c, v in self.segment.items())
        return orders.with_columns(
            pl.when(mask)
            .then(pl.col("net_amount") * (1 + self.magnitude))
            .otherwise(pl.col("net_amount"))
            .alias("net_amount")
        )

    def driver_node(self) -> str:
        return f"price/{_segment_id(self.segment)}"

    def evidence(self) -> list[EvidenceRef]:
        return [
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.net_amount"),
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.quantity"),
            EvidenceRef(kind=EvidenceKind.DRIVER, ref=self.driver_node()),
        ]


@dataclass
class VolumeEffect:
    segment: dict[str, str]
    magnitude: float
    seed: int = 0
    cause_type: CauseType = CauseType.VOLUME

    def apply(self, orders: pl.DataFrame) -> pl.DataFrame:
        """Drop a share ``-magnitude`` of the segment's orders (negative magnitude only)."""
        if self.magnitude >= 0:
            raise NotImplementedError("volume increases: duplicate sampled orders (TODO)")
        mask = pl.all_horizontal(pl.col(c) == v for c, v in self.segment.items())
        segment = orders.filter(mask)
        kept = segment.sample(fraction=1 + self.magnitude, seed=self.seed)
        return pl.concat([orders.filter(~mask), kept])

    def driver_node(self) -> str:
        return f"volume/{_segment_id(self.segment)}"

    def evidence(self) -> list[EvidenceRef]:
        return [
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.quantity"),
            EvidenceRef(kind=EvidenceKind.DRIVER, ref=self.driver_node()),
        ]


# TODO: MixEffect, SegmentChurn, FxEffect (real ECB shocks), ShiftedSeasonality (real Easter
# dates), Cannibalization. See the cause taxonomy in varia-common docs/SPEC.md.
