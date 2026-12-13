"""Causal driver graph: revenue = sum over segments of volume x price (x fx)."""

from __future__ import annotations

from itertools import product

from varia_common.graphs import DriverGraph, DriverNode, DriverOp


def _segment_id(segment: dict[str, str]) -> str:
    return "/".join(segment.values())


def build_revenue_graph(dimensions: dict[str, list[str]], *, with_fx: bool = False) -> DriverGraph:
    """Build ``revenue -> revenue/<segment> -> {volume, price, fx}/<segment>``.

    ``dimensions`` maps a dimension to its members, e.g. ``{"region": ["North", "South"]}``.
    Segments are the cartesian product of all members.
    """
    names = list(dimensions)
    segments = [dict(zip(names, values, strict=True)) for values in product(*dimensions.values())]
    nodes: list[DriverNode] = []
    segment_nodes = []
    for segment in segments:
        sid = _segment_id(segment)
        leaves = ["volume", "price", *(["fx"] if with_fx else [])]
        children = tuple(f"{leaf}/{sid}" for leaf in leaves)
        segment_nodes.append(f"revenue/{sid}")
        nodes.append(
            DriverNode(
                id=f"revenue/{sid}",
                label=f"Revenue {sid}",
                op=DriverOp.PRODUCT,
                children=children,
                segment=segment,
            )
        )
        nodes += [
            DriverNode(id=c, label=c.replace("/", " "), op=DriverOp.LEAF, segment=segment)
            for c in children
        ]
    root = DriverNode(id="revenue", label="Revenue", op=DriverOp.SUM, children=tuple(segment_nodes))
    return DriverGraph(kpi="revenue", root="revenue", nodes=(root, *nodes))
