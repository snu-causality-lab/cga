from __future__ import annotations

from collections.abc import Iterable
from enum import Enum, auto

from .directed_bidirected import DirectedBidirectedGraph
from .errors import SeparationDomainError
from .separation import _edge_atoms, _normalize_query_sets


class _Incidence(Enum):
    ARROW = auto()
    INTERNAL_TAIL = auto()
    EXTERNAL_TAIL = auto()


def _directed_components(graph: DirectedBidirectedGraph) -> dict[str, str]:
    """Label the directed strongly connected components with Kosaraju's algorithm."""
    children: dict[str, list[str]] = {node: [] for node in graph.nodes}
    parents: dict[str, list[str]] = {node: [] for node in graph.nodes}
    for source, target in graph.directed:
        children[source].append(target)
        parents[target].append(source)

    visited: set[str] = set()
    finish_order: list[str] = []
    for root in graph.nodes:
        if root in visited:
            continue
        visited.add(root)
        search = [(root, iter(children[root]))]
        while search:
            vertex, remaining = search[-1]
            child = next(remaining, None)
            if child is None:
                finish_order.append(vertex)
                search.pop()
            elif child not in visited:
                visited.add(child)
                search.append((child, iter(children[child])))

    component: dict[str, str] = {}
    for root in reversed(finish_order):
        if root in component:
            continue
        component[root] = root
        pending = [root]
        while pending:
            for parent in parents[pending.pop()]:
                if parent not in component:
                    component[parent] = root
                    pending.append(parent)
    return component


def sigma_separated_sets(
    graph: DirectedBidirectedGraph,
    left: str | Iterable[str],
    right: str | Iterable[str],
    given: str | Iterable[str] = (),
) -> bool:
    """Return whether two vertex sets are σ-separated in a directed mixed graph.

    Endpoints are nonempty and pairwise disjoint from each other and from
    the conditioning set. Use the marked-walk blocking rules in Definition 8
    of the Mooij–Claassen (2020) supplement.
    """
    if not isinstance(graph, DirectedBidirectedGraph):
        raise SeparationDomainError("σ-separation requires a directed-bidirected graph")
    left_set, right_set, given_set = _normalize_query_sets(graph.nodes, left, right, given)
    ancestors = graph.directed_ancestors_reflexive(given_set)
    component = _directed_components(graph)
    adjacency: dict[str, list[tuple[str, _Incidence, _Incidence]]] = {
        node: [] for node in graph.nodes
    }
    for first, arrow_first, second, arrow_second in _edge_atoms(graph):
        tail = (
            _Incidence.INTERNAL_TAIL
            if component[first] == component[second]
            else _Incidence.EXTERNAL_TAIL
        )
        at_first = _Incidence.ARROW if arrow_first else tail
        at_second = _Incidence.ARROW if arrow_second else tail
        adjacency[first].append((second, at_first, at_second))
        adjacency[second].append((first, at_second, at_first))

    # The earlier walk matters only through its mark at the current vertex
    # and, for a tail, whether it points outside the current component.
    visited = {
        (neighbor, at_neighbor)
        for source in left_set
        for neighbor, _, at_neighbor in adjacency[source]
    }
    pending = list(visited)
    while pending:
        current, incoming = pending.pop()
        if current in right_set:
            return False
        for neighbor, outgoing, at_neighbor in adjacency[current]:
            if incoming is _Incidence.ARROW and outgoing is _Incidence.ARROW:
                if current not in ancestors:
                    continue
            elif current in given_set and _Incidence.EXTERNAL_TAIL in (incoming, outgoing):
                continue
            state = (neighbor, at_neighbor)
            if state not in visited:
                visited.add(state)
                pending.append(state)
    return True


def sigma_separated(
    graph: DirectedBidirectedGraph,
    left: str,
    right: str,
    given: str | Iterable[str] = (),
) -> bool:
    """Return whether two distinct vertices are σ-separated."""
    return sigma_separated_sets(graph, (left,), (right,), given)
