"""Maximum-cardinality enumeration of consistent DAG extensions."""

from __future__ import annotations

from collections.abc import Iterator

from ._validation import node_positions
from .ancestral import _directed_edges
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .pdag import CPDAG, MPDAG, PDAGDomainError


def _undirected_components(neighbors: dict[str, set[str]]) -> dict[str, str]:
    components: dict[str, str] = {}
    for start in neighbors:
        if start in components:
            continue
        components[start] = start
        pending = [start]
        while pending:
            for neighbor in neighbors[pending.pop()]:
                if neighbor not in components:
                    components[neighbor] = start
                    pending.append(neighbor)
    return components


def _mcs_orders(
    neighbors: dict[str, set[str]], parents: dict[str, set[str]],
) -> Iterator[tuple[str, ...]]:
    positions = node_positions(tuple(neighbors))
    remaining = set(neighbors)
    scores = dict.fromkeys(neighbors, 0)
    order: list[str] = []

    def choices() -> Iterator[str]:
        peak = max(scores[v] for v in remaining)
        first = min(
            (v for v in remaining if scores[v] == peak and parents[v].isdisjoint(remaining)),
            key=positions.__getitem__, default=None,
        )
        if first is None:
            raise RuntimeError("a validated bucket has no eligible maximum-cardinality vertex")
        yield first
        # The prefix has been restored. Eligible vertices in other connected
        # components give no new orientations at this position.
        seen = {first}
        alternatives: list[str] = []
        pending = [first]
        while pending:
            for neighbor in (neighbors[pending.pop()] & remaining) - seen:
                seen.add(neighbor)
                if scores[neighbor] == peak and parents[neighbor].isdisjoint(remaining):
                    alternatives.append(neighbor)
                    pending.append(neighbor)
        alternatives.sort(key=positions.__getitem__)
        yield from alternatives

    # Explicit recursion frames keep streaming valid on graphs deeper than
    # Python's call stack. A frame's candidates share the same search prefix.
    frames: list[Iterator[str]] = []
    while True:
        if remaining:
            frames.append(choices())
        else:
            yield tuple(order)

        while frames:
            if len(order) == len(frames):
                previous = order.pop()
                for neighbor in neighbors[previous] & remaining:
                    scores[neighbor] -= 1
                remaining.add(previous)
            vertex = next(frames[-1], None)
            if vertex is None:
                frames.pop()
                continue
            remaining.remove(vertex)
            order.append(vertex)
            for neighbor in neighbors[vertex] & remaining:
                scores[neighbor] += 1
            break
        else:
            return


def _extensions(topology: EndpointMarkedGraph) -> Iterator[DAG]:
    fixed = _directed_edges(topology)
    lines = tuple((a, b) for a, a_mark, b, b_mark in topology.edges
                  if a_mark is b_mark is Mark.TAIL)
    if not lines:
        yield DAG.from_graph(DirectedBidirectedGraph(nodes=topology.nodes, directed=fixed))
        return

    neighbors: dict[str, set[str]] = {v: set() for v in topology.nodes}
    for a, b in lines:
        neighbors[a].add(b)
        neighbors[b].add(a)
    buckets = _undirected_components(neighbors)
    parents: dict[str, set[str]] = {v: set() for v in topology.nodes}
    for a, b in fixed:
        if buckets[a] == buckets[b]:
            neighbors[a].add(b)
            neighbors[b].add(a)
            parents[b].add(a)

    active = {v: adjacent for v, adjacent in neighbors.items() if adjacent}
    for order in _mcs_orders(active, parents):
        positions = node_positions(order)
        oriented = tuple((a, b) if positions[a] < positions[b] else (b, a) for a, b in lines)
        yield DAG.from_graph(DirectedBidirectedGraph(
            nodes=topology.nodes, directed=(*fixed, *oriented),
        ))


def iter_dag_extensions(graph: CPDAG | MPDAG) -> Iterator[DAG]:
    """Lazily enumerate all consistent extensions of a validated CPDAG or MPDAG.

    Traverses tied maximum-cardinality choices as in Wienöbst et al. (2023),
    Algorithms 1 and 6–7. The graph's vertex order breaks traversal ties.
    """
    if not isinstance(graph, (CPDAG, MPDAG)):
        raise PDAGDomainError("DAG enumeration requires a validated CPDAG or MPDAG")
    return _extensions(graph.topology)
