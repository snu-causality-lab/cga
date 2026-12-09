"""Validated chain graphs and LWF graphical separation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations
from types import MappingProxyType
from typing import final

from ._immutable import _ImmutableValue
from ._validation import node_positions, require_vertex
from .ancestral import _directed_edges, _directed_part_is_acyclic
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError, SeparationDomainError
from .separation import _normalize_query_sets
from .separators import _boundary_reachable


@final
@dataclass(frozen=True, slots=True)
class ChainGraph(_ImmutableValue):
    """Directed and undirected topology with no semidirected cycle."""

    topology: EndpointMarkedGraph
    _component: Mapping[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        topology = self.topology
        if not isinstance(topology, EndpointMarkedGraph):
            raise GraphValidationError("chain graphs require endpoint-marked topology")
        lines: dict[str, set[str]] = {node: set() for node in topology.nodes}
        for left, left_mark, right, right_mark in topology.edges:
            if Mark.CIRCLE in (left_mark, right_mark) or left_mark is right_mark is Mark.ARROW:
                raise GraphValidationError("chain graphs permit only directed and undirected edges")
            if left_mark is right_mark is Mark.TAIL:
                lines[left].add(right)
                lines[right].add(left)

        component: dict[str, str] = {}
        for root in topology.nodes:
            if root in component:
                continue
            component[root] = root
            pending = [root]
            while pending:
                for neighbor in lines[pending.pop()]:
                    if neighbor not in component:
                        component[neighbor] = root
                        pending.append(neighbor)

        quotient = frozenset((component[a], component[b]) for a, b in _directed_edges(topology))
        roots = tuple(node for node in topology.nodes if component[node] == node)
        if not _directed_part_is_acyclic(roots, quotient):
            raise GraphValidationError("chain graph contains a semidirected cycle")
        object.__setattr__(self, "_component", MappingProxyType(component))

    @classmethod
    def from_graph(cls, graph: EndpointMarkedGraph) -> ChainGraph:
        return cls(graph)

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("ChainGraph cannot be subclassed")


def _lwf_moral_graph(
    graph: ChainGraph, seeds: frozenset[str],
) -> tuple[frozenset[str], dict[str, set[str]]]:
    """Form the undirected moral graph on the LWF ancestral closure."""
    component = graph._component
    parents: dict[str, set[str]] = {root: set() for root in component.values()}
    for parent, child in _directed_edges(graph.topology):
        parents[component[child]].add(parent)

    included = {component[vertex] for vertex in seeds}
    pending = list(included)
    while pending:
        for parent in parents[pending.pop()]:
            root = component[parent]
            if root not in included:
                included.add(root)
                pending.append(root)

    retained = frozenset(node for node, root in component.items() if root in included)
    adjacency: dict[str, set[str]] = {node: set() for node in retained}
    for left, _, right, _ in graph.topology.edges:
        if left in retained and right in retained:
            adjacency[left].add(right)
            adjacency[right].add(left)
    for root in included:
        for left, right in combinations(parents[root], 2):
            adjacency[left].add(right)
            adjacency[right].add(left)
    return retained, adjacency


def lwf_separated_sets(
    graph: ChainGraph,
    left: str | Iterable[str],
    right: str | Iterable[str],
    given: str | Iterable[str] = (),
) -> bool:
    """Test LWF separation after moralizing the ancestral closure of a query."""
    if not isinstance(graph, ChainGraph):
        raise SeparationDomainError("LWF separation requires a validated chain graph")
    x, y, z = _normalize_query_sets(graph.topology.nodes, left, right, given)
    _, adjacency = _lwf_moral_graph(graph, x | y | z)
    return _boundary_reachable(adjacency, x, z).isdisjoint(y)


def lwf_separated(
    graph: ChainGraph, left: str, right: str, given: str | Iterable[str] = (),
) -> bool:
    """Return whether two distinct vertices are LWF-separated."""
    if not isinstance(graph, ChainGraph):
        raise SeparationDomainError("LWF separation requires a validated chain graph")
    positions = node_positions(graph.topology.nodes)
    return lwf_separated_sets(
        graph, require_vertex(positions, left), require_vertex(positions, right), given,
    )


def lwf_minimal_complexes(graph: ChainGraph) -> tuple[tuple[str, ...], ...]:
    """Return the induced paths A → C₁ — ... — Cₖ ← B, with k at least one.

    Each path is listed in the direction that starts at the earlier of its
    two endpoints in the declared vertex order.
    """
    if not isinstance(graph, ChainGraph):
        raise GraphValidationError("LWF complexes require a validated chain graph")
    topology = graph.topology
    positions = node_positions(topology.nodes)
    parents: dict[str, set[str]] = {node: set() for node in topology.nodes}
    adjacency: dict[str, set[str]] = {node: set() for node in topology.nodes}
    lines: dict[str, set[str]] = {node: set() for node in topology.nodes}
    arrows = _directed_edges(topology)
    for source, target in arrows:
        parents[target].add(source)
    for left, left_mark, right, right_mark in topology.edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
        if left_mark is right_mark is Mark.TAIL:
            lines[left].add(right)
            lines[right].add(left)

    complexes: list[tuple[str, ...]] = []
    for source, child in arrows:
        pending: list[tuple[str, ...]] = [(source, child)]
        while pending:
            path = pending.pop()
            last = path[-1]
            for parent in parents[last]:
                if positions[source] < positions[parent] and adjacency[parent].isdisjoint(path[:-1]):
                    complexes.append((*path, parent))
            for neighbor in lines[last]:
                if neighbor not in path and adjacency[neighbor].isdisjoint(path[:-1]):
                    pending.append((*path, neighbor))
    return tuple(sorted(complexes, key=lambda path: tuple(positions[node] for node in path)))
