"""Data causes: the variance is an artefact of the pipeline, located at a lineage node."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl
from varia_common.task import EvidenceKind, EvidenceRef
from varia_common.taxonomy import CauseType

from varia_env.causes.base import segment_mask
from varia_env.graphs.lineage import FACT, RAW


@dataclass
class DuplicatingJoin:
    """A join on a non-unique key duplicates a share ``magnitude`` of the segment's fact lines.

    The source extract is untouched: counting lines in raw_sales vs fct_sales reveals it.
    """

    segment: dict[str, str]
    magnitude: float
    cause_type: CauseType = field(default=CauseType.DUPLICATING_JOIN)

    def apply(self, lines: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
        seed = int(rng.integers(2**31))
        dupes = (
            lines.filter(segment_mask(self.segment) & pl.col("in_fact"))
            .sample(fraction=self.magnitude, seed=seed)
            .with_columns(pl.lit(False).alias("in_raw"))
        )
        return pl.concat([lines, dupes])

    def driver_node(self) -> str:
        return FACT

    def evidence(self) -> list[EvidenceRef]:
        return [
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.order_id"),
            EvidenceRef(kind=EvidenceKind.LINEAGE, ref=FACT),
            EvidenceRef(kind=EvidenceKind.TABLE, ref=RAW),
        ]


@dataclass
class UnitChange:
    """The source starts sending the segment's amounts in thousands; fct_sales does not convert."""

    segment: dict[str, str]
    magnitude: float = -0.999
    cause_type: CauseType = field(default=CauseType.UNIT_CHANGE)

    def apply(self, lines: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
        mask = segment_mask(self.segment)
        return lines.with_columns(
            pl.when(mask).then(pl.col("amount") / 1000).otherwise(pl.col("amount")).alias("amount"),
            pl.when(mask).then("k" + pl.col("unit")).otherwise(pl.col("unit")).alias("unit"),
        ).with_columns(
            pl.when(mask).then(pl.col("amount")).otherwise(pl.col("net_amount")).alias("net_amount")
        )

    def driver_node(self) -> str:
        return RAW

    def evidence(self) -> list[EvidenceRef]:
        return [
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="raw_sales.unit"),
            EvidenceRef(kind=EvidenceKind.LINEAGE, ref=RAW),
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.net_amount"),
        ]
