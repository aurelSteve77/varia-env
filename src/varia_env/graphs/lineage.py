"""Lineage graph: how the dashboard KPI is computed from the source extract (dbt-like models)."""

from __future__ import annotations

from varia_common.graphs import LineageGraph, LineageNode

RAW = "raw_sales"
FACT = "fct_sales"
KPI = "kpi_revenue_monthly"


def build_revenue_lineage() -> LineageGraph:
    """raw_sales -> fct_sales -> kpi_revenue_monthly."""
    return LineageGraph(
        nodes=(
            LineageNode(
                id=RAW,
                description="Order lines as exported by the source system, with their unit.",
            ),
            LineageNode(
                id=FACT,
                upstream=(RAW,),
                sql="SELECT ... FROM raw_sales JOIN dim_* USING (...)",
                description="Order lines joined to dimension keys; amounts taken as is.",
            ),
            LineageNode(
                id=KPI,
                upstream=(FACT,),
                sql="SELECT month, SUM(net_amount) FROM fct_sales GROUP BY month",
                description="Monthly revenue shown on the dashboard.",
            ),
        )
    )
