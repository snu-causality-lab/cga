"""Global parameter identifiability of acyclic linear structural models."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from ..directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from ..errors import GraphValidationError, IdentificationDomainError
from ..identification import _reachable_closure
from ..subgraph import induced_subgraph


@dataclass(frozen=True, slots=True)
class GlobalIdentificationObstruction:
    """Spanning directed and bidirected trees on an obstructing induced set.

    Directed edges point toward `root`. A bidirected edge is stored in the
    original graph's vertex order.
    """

    root: str
    vertices: tuple[str, ...]
    directed_tree: tuple[tuple[str, str], ...]
    bidirected_tree: tuple[tuple[str, str], ...]


def _spanning_tree(
    vertices: tuple[str, ...],
    root: str,
    neighbors: Callable[[str], frozenset[str]],
) -> tuple[tuple[str, str], ...]:
    positions = {vertex: index for index, vertex in enumerate(vertices)}
    unseen = set(vertices) - {root}
    pending = deque([root])
    edges: list[tuple[str, str]] = []
    while pending and unseen:
        closer = pending.popleft()
        for farther in sorted(unseen & neighbors(closer), key=positions.__getitem__):
            unseen.remove(farther)
            pending.append(farther)
            edges.append((farther, closer))
    if unseen:
        raise AssertionError("a nonsingleton reachable closure must admit both spanning trees")
    return tuple(edges)


def find_global_identifiability_obstruction(
    graph: DAG | AcyclicDirectedBidirectedGraph | DirectedBidirectedGraph,
) -> GlobalIdentificationObstruction | None:
    """Test injectivity of the linear SEM covariance parametrization.

    Applies Theorem 2 of Drton, Foygel and Sullivant (2011) to an acyclic
    directed-bidirected graph, including graphs with bows. Returns `None`
    exactly when the parametrization is globally injective. Otherwise the
    result exhibits an induced vertex set with a converging arborescence and
    a connected bidirected part. The model permits zero parameters on
    present edges, and the error covariance is positive definite with
    zeros at missing bidirected edges.
    """
    if isinstance(graph, (DAG, AcyclicDirectedBidirectedGraph)):
        topology = graph.topology
    elif isinstance(graph, DirectedBidirectedGraph):
        try:
            topology = AcyclicDirectedBidirectedGraph(graph).topology
        except GraphValidationError as error:
            raise IdentificationDomainError(
                "global identifiability by Theorem 2 requires an acyclic directed part"
            ) from error
    else:
        raise IdentificationDomainError(
            "global identifiability requires an acyclic directed-bidirected or DAG graph"
        )

    if not topology.bidirected:
        return None

    # The bidirected part of an obstruction is connected, so each candidate
    # is contained in a single district. Its root has a nonsingleton reachable
    # closure, which is itself an obstructing set.
    positions = {vertex: index for index, vertex in enumerate(topology.nodes)}
    for district in topology.districts():
        if len(district) == 1:
            continue
        component = induced_subgraph(topology, district)
        for root in component.nodes:
            closure, _ = _reachable_closure(component, frozenset({root}))
            if len(closure) == 1:
                continue
            vertices = tuple(vertex for vertex in component.nodes if vertex in closure)
            directed_tree = _spanning_tree(vertices, root, component.directed_parents)
            bidirected_tree = _spanning_tree(vertices, root, component.bidirected_neighbors)
            return GlobalIdentificationObstruction(
                root,
                vertices,
                directed_tree,
                tuple((a, b) if positions[a] < positions[b] else (b, a)
                      for a, b in bidirected_tree),
            )
    return None
