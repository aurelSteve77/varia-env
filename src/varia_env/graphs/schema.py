"""Warehouse schema graph: star or snowflake schema, decoy tables and name obfuscation."""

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


def build_star_schema(
    dimensions: list[str], *, n_decoys: int = 0, obfuscation: int = 0, seed: int = 0
) -> SchemaGraph:
    """A sales fact table, a budget fact table and one dimension table per dimension."""
    rng = random.Random(seed)
    tables: list[Table] = []
    fks: list[ForeignKey] = []
    fact_cols = [
        Column(name="order_id", dtype="VARCHAR", role=ColumnRole.KEY),
        Column(name="order_date", dtype="DATE", role=ColumnRole.TIME),
        Column(name="quantity", dtype="DOUBLE", role=ColumnRole.MEASURE),
        Column(name="net_amount", dtype="DOUBLE", role=ColumnRole.MEASURE),
        Column(name="currency", dtype="VARCHAR", role=ColumnRole.DIMENSION),
    ]
    for dim in dimensions:
        dim_table = obfuscate(f"dim_{dim}", obfuscation, rng)
        key = f"{dim}_id"
        fact_cols.append(Column(name=key, dtype="VARCHAR", role=ColumnRole.KEY))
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
        fks.append(
            ForeignKey(from_table="fct_sales", from_column=key, to_table=dim_table, to_column=key)
        )
    tables.insert(0, Table(name="fct_sales", kind=TableKind.FACT, columns=tuple(fact_cols)))
    tables.append(
        Table(
            name="fct_budget",
            kind=TableKind.FACT,
            columns=(
                Column(name="month", dtype="DATE", role=ColumnRole.TIME),
                *(Column(name=f"{d}_id", dtype="VARCHAR", role=ColumnRole.KEY) for d in dimensions),
                Column(name="budget_amount", dtype="DOUBLE", role=ColumnRole.MEASURE),
            ),
        )
    )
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
