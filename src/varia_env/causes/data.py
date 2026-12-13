"""Data causes: the variance is an artefact of the pipeline, planted in the lineage."""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl
from varia_common.task import EvidenceKind, EvidenceRef
from varia_common.taxonomy import CauseType


@dataclass
class DuplicatingJoin:
    """A join on a non-unique dimension key duplicates part of the segment's orders."""

    segment: dict[str, str]
    magnitude: float
    """Share of the segment's orders that get duplicated."""
    seed: int = 0
    cause_type: CauseType = field(default=CauseType.DUPLICATING_JOIN)

    def apply(self, orders: pl.DataFrame) -> pl.DataFrame:
        mask = pl.all_horizontal(pl.col(c) == v for c, v in self.segment.items())
        dupes = orders.filter(mask).sample(fraction=self.magnitude, seed=self.seed)
        return pl.concat([orders, dupes])

    def driver_node(self) -> str | None:
        return None

    def evidence(self) -> list[EvidenceRef]:
        return [
            EvidenceRef(kind=EvidenceKind.LINEAGE, ref="stg_sales"),
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.order_id"),
        ]


@dataclass
class UnitChange:
    """A source switches from EUR to kEUR for the segment."""

    segment: dict[str, str]
    magnitude: float = -0.999
    cause_type: CauseType = field(default=CauseType.UNIT_CHANGE)

    def apply(self, orders: pl.DataFrame) -> pl.DataFrame:
        mask = pl.all_horizontal(pl.col(c) == v for c, v in self.segment.items())
        return orders.with_columns(
            pl.when(mask)
            .then(pl.col("net_amount") / 1000)
            .otherwise(pl.col("net_amount"))
            .alias("net_amount")
        )

    def driver_node(self) -> str | None:
        return None

    def evidence(self) -> list[EvidenceRef]:
        return [
            EvidenceRef(kind=EvidenceKind.LINEAGE, ref="raw_sales"),
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.net_amount"),
        ]
