"""Interface of a planted cause."""

from __future__ import annotations

from typing import Protocol

import polars as pl
from varia_common.task import EvidenceRef, GoldCause
from varia_common.taxonomy import CauseType


class PlantedCause(Protocol):
    """Perturbs the order-level actuals of one segment and reports its ground truth."""

    segment: dict[str, str]
    magnitude: float
    cause_type: CauseType

    def apply(self, orders: pl.DataFrame) -> pl.DataFrame:
        """Return the perturbed orders. Rows outside the segment must not change."""
        ...

    def driver_node(self) -> str | None:
        """Driver graph node carrying the cause (``None`` for data causes)."""
        ...

    def evidence(self) -> list[EvidenceRef]:
        """Objects an analyst must inspect to establish the cause."""
        ...


def gold_cause(cause: PlantedCause, before: pl.DataFrame, after: pl.DataFrame) -> GoldCause:
    """Ground truth of ``cause``: its impact is measured on the data, not assumed."""
    impact = float(after["net_amount"].sum()) - float(before["net_amount"].sum())
    return GoldCause(
        cause_type=cause.cause_type,
        driver_node=cause.driver_node(),
        segment=cause.segment,
        impact=impact,
    )
