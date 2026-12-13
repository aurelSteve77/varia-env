"""Warehouse schema graph: star schema, source extract, decoy tables and name obfuscation."""

from __future__ import annotations

import random

from varia_common.graphs import Column, ColumnRole, ForeignKey, SchemaGraph, Table, TableKind

OBFUSCATION_SUFFIXES = ("", "_v2", "_lvl3", "_x")


def obfuscate(name: str, level: int, rng: random.Random) -> str:
    """Level 0 keeps clear names; higher levels abbreviate and add opaque suffixes."""
    if level <= 0:
        return name
    parts = name.split("_")
    if level >= 2:
        parts = [p[:4] for p in parts]
    suffix = rng.choice(OBFUSCATION_SUFFIXES[1:]) if level >= 3 else ""
    return "_".join(parts) + suffix


def dimension_table_name(dim: str, obfuscation: int, seed: int) -> str:
    return obfuscate(f"dim_{dim}", obfuscation, random.Random(f"{seed}-{dim}"))


def build_star_schema(
    dimensions: list[str], *, n_decoys: int = 0, obfuscation: int = 0, seed: int = 0
) -> SchemaGraph:
    """Source extract, sales fact, budget fact and one dimension table per dimension."""
    tables: list[Table] = [
        Table(
            name="raw_sales",
            kind=TableKind.STAGING,
            description="Order lines as exported by the source system.",
            columns=(
                Column(name="order_id", dtype="VARCHAR", role=ColumnRole.KEY),
                Column(name="order_date", dtype="DATE", role=ColumnRole.TIME),
                *(
                    Column(name=f"{d}_name", dtype="VARCHAR", role=ColumnRole.DIMENSION)
                    for d in dimensions
                ),
                Column(name="quantity", dtype="DOUBLE", role=ColumnRole.MEASURE),
                Column(name="amount", dtype="DOUBLE", role=ColumnRole.MEASURE),
                Column(name="unit", dtype="VARCHAR", role=ColumnRole.DIMENSION),
            ),
        )
    ]
    fks: list[ForeignKey] = []
    fact_cols = [
        Column(name="order_id", dtype="VARCHAR", role=ColumnRole.KEY),
        Column(name="order_date", dtype="DATE", role=ColumnRole.TIME),
    ]
    budget_cols = [Column(name="month", dtype="DATE", role=ColumnRole.TIME)]
    for dim in dimensions:
        dim_table = dimension_table_name(dim, obfuscation, seed)
        key = f"{dim}_id"
        fact_cols.append(Column(name=key, dtype="VARCHAR", role=ColumnRole.KEY))
        budget_cols.append(Column(name=key, dtype="VARCHAR", role=ColumnRole.KEY))
        tables.append(
            Table(
                name=dim_table,
                kind=TableKind.DIMENSION,
                columns=(
                    Column(name=key, dtype="VARCHAR", role=ColumnRole.KEY),
                    Column(name=f"{dim}_name", dtype="VARCHAR", role=ColumnRole.DIMENSION),
                ),
            )
        )
        for fact in ("fct_sales", "fct_budget"):
            fks.append(
                ForeignKey(from_table=fact, from_column=key, to_table=dim_table, to_column=key)
            )
    fact_cols += [
        Column(name="quantity", dtype="DOUBLE", role=ColumnRole.MEASURE),
        Column(name="net_amount", dtype="DOUBLE", role=ColumnRole.MEASURE),
        Column(name="currency", dtype="VARCHAR", role=ColumnRole.DIMENSION),
    ]
    budget_cols += [
        Column(name="budget_quantity", dtype="DOUBLE", role=ColumnRole.MEASURE),
        Column(name="budget_amount", dtype="DOUBLE", role=ColumnRole.MEASURE),
    ]
    tables.insert(0, Table(name="fct_sales", kind=TableKind.FACT, columns=tuple(fact_cols)))
    tables.insert(1, Table(name="fct_budget", kind=TableKind.FACT, columns=tuple(budget_cols)))
    for i in range(n_decoys):
        tables.append(
            Table(
                name=f"tmp_extract_{i:03d}",
                kind=TableKind.DECOY,
                columns=(
                    Column(name="id", dtype="VARCHAR", role=ColumnRole.KEY),
                    Column(name="amount", dtype="DOUBLE", role=ColumnRole.MEASURE),
                ),
            )
        )
    return SchemaGraph(tables=tuple(tables), foreign_keys=tuple(fks))
