"""Inclusion-minimal separators for LWF chain graphs."""

from __future__ import annotations

from collections.abc import Iterable

from ._validation import node_positions, normalize_seeds, require_vertex
from .chain_graph import ChainGraph, _lwf_moral_graph
from .errors import GraphValidationError
from .separators import SeparatorDomainError, _boundary_reachable


def _query(
    graph: ChainGraph, left: str, right: str, vertices: str | Iterable[str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    if not isinstance(graph, ChainGraph):
        raise SeparatorDomainError("LWF separator search requires a ChainGraph")
    positions = node_positions(graph.topology.nodes)
    try:
        x = frozenset({require_vertex(positions, left)})
        y = frozenset({require_vertex(positions, right)})
        selected = normalize_seeds(positions, vertices)
    except GraphValidationError as error:
        raise SeparatorDomainError(str(error)) from error
    if x == y:
        raise SeparatorDomainError("LWF separator endpoints must be distinct")
    if selected & (x | y):
        raise SeparatorDomainError("separator vertices must exclude query endpoints")
    return x, y, selected


def find_minimal_lwf_separator(
    graph: ChainGraph, left: str, right: str, *, allowed: str | Iterable[str] | None = None,
) -> tuple[str, ...] | None:
    """Find an inclusion-minimal LWF separator contained in the allowed set.

    The two endpoints are distinct vertices. Return an empty tuple when
    they are already separated, or None when no allowed separator exists.
    The result follows graph vertex order.
    """
    x, y, candidates = _query(graph, left, right, () if allowed is None else allowed)
    relevant, adjacency = _lwf_moral_graph(graph, x | y)
    eligible = relevant - x - y if allowed is None else candidates & relevant
    reached_left = _boundary_reachable(adjacency, x, eligible)
    if reached_left & y:
        return None
    # Theorem 12 reduces feasibility to this frozen moral graph. Algorithm 2
    # shrinks the feasible set by following its boundary from each endpoint.
    boundary_left = eligible & reached_left
    minimal = boundary_left & _boundary_reachable(adjacency, y, boundary_left)
    return tuple(vertex for vertex in graph.topology.nodes if vertex in minimal)


def lwf_separator_is_minimal(
    graph: ChainGraph, left: str, right: str, given: str | Iterable[str] = (),
) -> bool:
    """Check LWF separation and inclusion minimality for two distinct vertices."""
    x, y, candidate = _query(graph, left, right, given)
    relevant, adjacency = _lwf_moral_graph(graph, x | y)
    if not candidate <= relevant:
        return False
    reached_left = _boundary_reachable(adjacency, x, candidate)
    if reached_left & y:
        return False
    return candidate <= reached_left & _boundary_reachable(adjacency, y, candidate)
