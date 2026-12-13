"""Interface of a planted cause.

Causes operate on order *lines* holding both the source extract and the fact table view:
``order_id, order_date, <dims>, quantity, net_amount`` (fact), ``amount, unit`` (source extract)
and two flags, ``in_raw`` and ``in_fact``, telling which table each line ends up in.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import polars as pl
from varia_common.task import EvidenceRef, GoldCause
from varia_common.taxonomy import CauseType


def segment_id(segment: dict[str, str]) -> str:
    return "/".join(segment.values())


def segment_mask(segment: dict[str, str]) -> pl.Expr:
    return pl.all_horizontal(pl.col(c) == v for c, v in segment.items())


def fact_amount(lines: pl.DataFrame) -> float:
    return float(lines.filter(pl.col("in_fact"))["net_amount"].sum())


class PlantedCause(Protocol):
    segment: dict[str, str]
    magnitude: float
    cause_type: CauseType

    def apply(self, lines: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
        """Return perturbed lines. Lines outside the segment must not change."""
        ...

    def driver_node(self) -> str | None:
        """Driver graph node (business causes) or lineage node (data causes)."""
        ...

    def evidence(self) -> list[EvidenceRef]:
        """Objects an analyst must inspect to establish the cause."""
        ...


def gold_cause(cause: PlantedCause, before: pl.DataFrame, after: pl.DataFrame) -> GoldCause:
    """Ground truth of ``cause``: its impact is measured on the fact table, not assumed."""
    return GoldCause(
        cause_type=cause.cause_type,
        driver_node=cause.driver_node(),
        segment=cause.segment,
        impact=fact_amount(after) - fact_amount(before),
    )
