"""Interventional essential graph construction for known perfect targets."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations

from ._validation import node_positions, normalize_seeds
from .directed_bidirected import DAG
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import MarkovEquivalenceDomainError
from .experimental_design import unseparated_skeleton_edges
from .pdag import PDAG


def _structurally_protected(
    source: str,
    target: str,
    adjacent: dict[str, set[str]],
    parents: dict[str, set[str]],
    children: dict[str, set[str]],
    undirected: dict[str, set[str]],
) -> bool:
    # Definition 14(a)–(c): a parent at the source, an unshielded
    # collider at the target, or a directed two-edge path to the target.
    if (
        parents[source] - adjacent[target]
        or parents[target] - adjacent[source] - {source}
        or children[source] & parents[target]
    ):
        return True
    # Definition 14(d): two nonadjacent parents of the target that
    # are each linked to the source by an undirected edge.
    return any(
        right not in adjacent[left]
        for left, right in combinations(undirected[source] & parents[target], 2)
    )


def dag_interventional_essential_graph(
    graph: DAG, targets: Iterable[str | Iterable[str]],
) -> PDAG:
    """Construct a DAG's Hauser–Bühlmann interventional essential graph.

    The target family must be nonempty and leave each vertex untouched in
    at least one regime. An empty target set denotes observation.
    """
    if not isinstance(graph, DAG):
        raise MarkovEquivalenceDomainError("interventional essential graph requires a validated DAG")
    if isinstance(targets, (str, bytes)):
        raise MarkovEquivalenceDomainError("supply a collection of intervention target sets")
    topology = graph.topology
    positions = node_positions(topology.nodes)
    try:
        regimes = tuple(normalize_seeds(positions, target) for target in targets)
    except TypeError as error:
        raise MarkovEquivalenceDomainError("intervention target sets must be iterable") from error
    if not regimes or frozenset.intersection(*regimes):
        raise MarkovEquivalenceDomainError("the intervention target collection must be conservative")

    unseparated = {
        frozenset(edge) for edge in unseparated_skeleton_edges(graph, targets=regimes)
    }
    candidates = tuple(edge for edge in topology.directed if frozenset(edge) in unseparated)
    parents: dict[str, set[str]] = {v: set() for v in topology.nodes}
    children: dict[str, set[str]] = {v: set() for v in topology.nodes}
    undirected: dict[str, set[str]] = {v: set() for v in topology.nodes}
    for source, target in topology.directed:
        parents[target].add(source)
        children[source].add(target)
    adjacent = {v: parents[v] | children[v] for v in topology.nodes}

    while True:
        changed = False
        for source, target in candidates:
            if target not in children[source] or _structurally_protected(
                source, target, adjacent, parents, children, undirected,
            ):
                continue
            parents[target].remove(source)
            children[source].remove(target)
            undirected[source].add(target)
            undirected[target].add(source)
            changed = True
        if not changed:
            break

    return PDAG.from_graph(EndpointMarkedGraph(
        nodes=topology.nodes,
        edges=(
            (a, Mark.TAIL, b, Mark.ARROW if b in children[a] else Mark.TAIL)
            for a, b in topology.directed
        ),
    ))
