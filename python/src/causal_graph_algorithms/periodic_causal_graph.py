"""Induced windows of the periodic ADMGs of Jahn et al. (CLeaR 2025)."""

from __future__ import annotations

from collections.abc import Iterable

from ._validation import node_positions, normalize_nodes, require_vertex
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DirectedBidirectedGraph
from .errors import GraphValidationError

_LaggedEdge = tuple[str, str, int]


def _normalize_templates(
    template: Iterable[_LaggedEdge], positions: dict[str, int], *, bidirected: bool,
) -> tuple[_LaggedEdge, ...]:
    edges: dict[_LaggedEdge, None] = {}
    for edge in template:
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            raise GraphValidationError("edge templates must be (source, target, lag) triples")
        left, right, lag = edge
        require_vertex(positions, left)
        require_vertex(positions, right)
        if type(lag) is not int or lag < 0:
            raise GraphValidationError("edge lag must be a nonnegative integer")
        if lag == 0:
            if left == right:
                raise GraphValidationError("contemporaneous self-loops are not allowed")
            if bidirected and positions[left] > positions[right]:
                left, right = right, left
        key = (left, right, lag)
        if key in edges:
            raise GraphValidationError(f"duplicate lagged edge: {key!r}")
        edges[key] = None
    return tuple(edges)


def periodic_admg_segment(
    *,
    rows: Iterable[str],
    first: int,
    last: int,
    directed: Iterable[_LaggedEdge] = (),
    bidirected: Iterable[_LaggedEdge] = (),
) -> AcyclicDirectedBidirectedGraph:
    """Build the induced segment G[first, last] of a periodic ADMG.

    A triple (A, B, lag) gives A@t -> B@(t+lag) or the corresponding
    bidirected edge for every t. Lag zero is contemporaneous. Node order
    is by time and then the given row order. Both ends must lie in the
    inclusive window.
    """
    if type(first) is not int or type(last) is not int or not 0 <= first <= last:
        raise GraphValidationError("window bounds must be integers with 0 <= first <= last")
    row_names = normalize_nodes(rows)
    if not row_names:
        raise GraphValidationError("the periodic graph must have at least one row")
    positions = node_positions(row_names)
    arrows = _normalize_templates(directed, positions, bidirected=False)
    links = _normalize_templates(bidirected, positions, bidirected=True)

    def instantiate(template: tuple[_LaggedEdge, ...]) -> Iterable[tuple[str, str]]:
        return (
            (f"{source}@{time}", f"{target}@{time + lag}")
            for source, target, lag in template
            for time in range(first, last + 1 - lag)
        )

    return AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=(f"{row}@{time}" for time in range(first, last + 1) for row in row_names),
        directed=instantiate(arrows),
        bidirected=instantiate(links),
    ))
