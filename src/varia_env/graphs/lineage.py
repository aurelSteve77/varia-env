"""Lineage graph: how the dashboard KPI is computed from raw tables (dbt-like models)."""

from __future__ import annotations

from varia_common.graphs import LineageGraph, LineageNode


def build_revenue_lineage(with_fx: bool = True) -> LineageGraph:
    """raw_sales -> stg_sales -> [stg_sales_eur] -> kpi_revenue_monthly."""
    nodes = [
        LineageNode(id="raw_sales", description="Orders as exported from the source system."),
        LineageNode(
            id="stg_sales",
            upstream=("raw_sales",),
            description="Typed, deduplicated orders joined to dimensions.",
        ),
    ]
    last = "stg_sales"
    if with_fx:
        nodes.append(
            LineageNode(
                id="stg_sales_eur",
                upstream=("stg_sales",),
                description="Amounts converted to EUR with ECB daily rates.",
            )
        )
        last = "stg_sales_eur"
    nodes.append(
        LineageNode(
            id="kpi_revenue_monthly",
            upstream=(last,),
            description="Monthly revenue shown on the dashboard.",
        )
    )
    return LineageGraph(nodes=tuple(nodes))
