"""Cluster separation and individual do-calculus rules for cyclic quotients."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from itertools import combinations, pairwise
from typing import final

from ._immutable import _ImmutableValue
from ._validation import node_positions, normalize_seeds, require_vertex
from .cluster_dag import ClusterPartition, _Edge, _Labels, _MicroGraph, _micro_topology
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DirectedBidirectedGraph
from .errors import GraphValidationError
from .separation import m_separated_sets
from .separator_search import SearchBudgetExceeded


def _typed_cluster_edges(
    partition: ClusterPartition, edges: Iterable[_Edge], *, symmetric: bool,
) -> frozenset[_Edge]:
    positions = node_positions(partition.clusters)
    normalized: set[_Edge] = set()
    for edge in edges:
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            raise GraphValidationError("cluster edges must be endpoint pairs")
        left, right = (require_vertex(positions, label) for label in edge)
        if left == right and len(partition.members[left]) == 1:
            raise GraphValidationError("a singleton cluster cannot have an internal edge")
        if symmetric and positions[left] > positions[right]:
            left, right = right, left
        if (left, right) in normalized:
            raise GraphValidationError(f"duplicate cluster edge: {(left, right)!r}")
        normalized.add((left, right))
    return frozenset(normalized)


@final
@dataclass(frozen=True, slots=True, init=False)
class CyclicClusterDAG(_ImmutableValue):
    """Yvernes et al. (2025), Definition 1, with typed internal-edge loops.

    The directed cluster quotient may have cycles. Its compatible variable-level
    graphs have an acyclic directed part. An edge from a cluster to itself
    requires an edge of that type between two distinct members of the cluster.
    """

    partition: ClusterPartition
    directed: frozenset[_Edge]
    bidirected: frozenset[_Edge]

    def __init__(
        self,
        partition: ClusterPartition,
        *,
        directed: Iterable[_Edge] = (),
        bidirected: Iterable[_Edge] = (),
    ) -> None:
        if not isinstance(partition, ClusterPartition):
            raise GraphValidationError("a cyclic C-DAG requires a cluster partition")
        arrows = _typed_cluster_edges(partition, directed, symmetric=False)
        arcs = _typed_cluster_edges(partition, bidirected, symmetric=True)
        singletons = tuple(cluster for cluster, members in partition.blocks if len(members) == 1)
        singleton_set = frozenset(singletons)
        predecessors: dict[str, list[str]] = {cluster: [] for cluster in singletons}
        for source, target in arrows:
            if source in singleton_set and target in singleton_set:
                predecessors[target].append(source)
        try:
            TopologicalSorter(predecessors).prepare()
        except CycleError as error:
            raise GraphValidationError("directed cycle among singleton clusters") from error
        object.__setattr__(self, "partition", partition)
        object.__setattr__(self, "directed", arrows)
        object.__setattr__(self, "bidirected", arcs)

    @classmethod
    def from_edges(
        cls,
        partition: ClusterPartition,
        *,
        directed: Iterable[_Edge] = (),
        bidirected: Iterable[_Edge] = (),
    ) -> CyclicClusterDAG:
        """Construct the quotient from directed and bidirected cluster edges."""
        return cls(partition, directed=directed, bidirected=bidirected)


def project_cyclic_cluster_dag(graph: _MicroGraph, partition: ClusterPartition) -> CyclicClusterDAG:
    """Project a DAG or ADMG onto a complete partition, including internal edges."""
    topology = _micro_topology(graph)
    if not isinstance(partition, ClusterPartition) or set(partition.vertices) != set(topology.nodes):
        raise GraphValidationError("the cluster partition must cover exactly the micrograph's vertices")
    positions = node_positions(partition.clusters)
    directed = {(partition.cluster_of(a), partition.cluster_of(b)) for a, b in topology.directed}
    bidirected = set()
    for a, b in topology.bidirected:
        left, right = partition.cluster_of(a), partition.cluster_of(b)
        bidirected.add((left, right) if positions[left] <= positions[right] else (right, left))
    return CyclicClusterDAG(partition, directed=directed, bidirected=bidirected)


def cyclic_cluster_dag_is_compatible(graph: _MicroGraph, clustered: CyclicClusterDAG) -> bool:
    """Check whether the given micrograph projects to exactly these typed edges."""
    topology = _micro_topology(graph)
    if not isinstance(clustered, CyclicClusterDAG):
        raise GraphValidationError("a validated cyclic C-DAG is required")
    partition = clustered.partition
    return set(topology.nodes) == set(partition.vertices) and project_cyclic_cluster_dag(graph, partition) == clustered


def _candidate_orders(graph: CyclicClusterDAG) -> Iterator[tuple[str, ...]]:
    partition = graph.partition
    members = partition.members
    parents: dict[str, list[str]] = {cluster: [] for cluster in partition.clusters}
    for source, target in sorted(graph.directed):
        if source != target:
            parents[target].append(source)
    try:
        block_order = tuple(TopologicalSorter(parents).static_order())
    except CycleError:
        pass
    else:
        # This order allows every cross-block arrow. One maximal graph suffices.
        yield tuple(vertex for cluster in block_order for vertex in members[cluster])
        return

    # Within each block the member names can stand for their topological ranks.
    # A required arrow A -> B is feasible in such an order iff first(A) < last(B).
    vertices = partition.vertices
    predecessors: dict[str, set[str]] = {vertex: set() for vertex in vertices}
    for block in members.values():
        for earlier, later in pairwise(block):
            predecessors[later].add(earlier)
    for source, target in graph.directed:
        predecessors[members[target][-1]].add(members[source][0])

    order: list[str] = []
    used: set[str] = set()

    def available() -> Iterator[str]:
        return iter(tuple(vertex for vertex in vertices if vertex not in used and predecessors[vertex] <= used))

    stack = [available()]
    while stack:
        vertex = next(stack[-1], None)
        if vertex is None:
            stack.pop()
            if order:
                used.remove(order.pop())
            continue
        order.append(vertex)
        used.add(vertex)
        if len(order) == len(vertices):
            yield tuple(order)
            used.remove(order.pop())
        else:
            stack.append(available())


def _maximal_micrographs(graph: CyclicClusterDAG, max_candidates: int) -> Iterator[DirectedBidirectedGraph]:
    if max_candidates == 0:
        raise SearchBudgetExceeded("cyclic C-DAG search exceeded max_candidates=0")
    partition = graph.partition
    members = partition.members
    directed = tuple((a, b) for left, right in graph.directed for a in members[left] for b in members[right] if a != b)
    bidirected = tuple(
        (a, b) for left, right in graph.bidirected
        for a, b in (combinations(members[left], 2) if left == right
                     else ((a, b) for a in members[left] for b in members[right]))
    )
    for index, order in enumerate(_candidate_orders(graph)):
        if index == max_candidates:
            raise SearchBudgetExceeded(f"cyclic C-DAG search exceeded max_candidates={max_candidates}")
        ranks = node_positions(order)
        yield DirectedBidirectedGraph(
            nodes=partition.vertices,
            directed=((a, b) for a, b in directed if ranks[a] < ranks[b]),
            bidirected=bidirected,
        )


def _cut_heads(graph: DirectedBidirectedGraph, vertices: frozenset[str]) -> DirectedBidirectedGraph:
    if not vertices:
        return graph
    return DirectedBidirectedGraph(
        nodes=graph.nodes,
        directed=((a, b) for a, b in graph.directed if b not in vertices),
        bidirected=((a, b) for a, b in graph.bidirected if a not in vertices and b not in vertices),
    )


def cyclic_cluster_d_separated(
    graph: CyclicClusterDAG,
    left: _Labels,
    right: _Labels,
    given: _Labels = (),
    *,
    max_candidates: int = 100_000,
) -> bool:
    """Test separation of whole clusters in every compatible micro-ADMG."""
    return check_cyclic_cluster_do_rule(
        graph, 1, exchange=left, outcomes=right, conditioned_on=given, max_candidates=max_candidates,
    )


def check_cyclic_cluster_do_rule(
    graph: CyclicClusterDAG,
    rule: int,
    *,
    interventions: _Labels = (),
    outcomes: _Labels,
    exchange: _Labels,
    conditioned_on: _Labels = (),
    max_candidates: int = 100_000,
) -> bool:
    """Test a single do-calculus rule in all compatible micrographs.

    The arguments correspond to W, Y, X, and Z of Yvernes et al. (2025),
    Theorem 2. ``exchange`` denotes the observations inserted/deleted by
    R1, the actions/observations exchanged by R2, or the actions inserted/deleted
    by R3. This is a bounded exact search over compatible topological orders.
    Exhausting ``max_candidates`` raises ``SearchBudgetExceeded``.
    """
    if not isinstance(graph, CyclicClusterDAG):
        raise GraphValidationError("a validated cyclic C-DAG is required")
    if type(rule) is not int or rule not in (1, 2, 3):
        raise GraphValidationError("rule must be 1, 2 or 3")
    if type(max_candidates) is not int or max_candidates < 0:
        raise GraphValidationError("max_candidates must be a nonnegative integer")
    partition = graph.partition
    positions = node_positions(partition.clusters)
    roles = tuple(normalize_seeds(positions, role) for role in (interventions, outcomes, exchange, conditioned_on))
    if not roles[1] or not roles[2]:
        raise GraphValidationError("outcomes and exchange must be nonempty")
    if any(left & right for left, right in combinations(roles, 2)):
        raise GraphValidationError("the four cluster roles must be disjoint")
    w, y, x, z = (
        frozenset(vertex for cluster in role for vertex in partition.members[cluster]) for role in roles
    )

    # An active path in any compatible micrograph persists in its maximal
    # supergraph for the same order. For R3, adding edges only grows An(Z)
    # after the W cut, so it can only shrink the second set of cut heads.
    for candidate in _maximal_micrographs(graph, max_candidates):
        mutilated = _cut_heads(candidate, w)
        if rule == 2:
            mutilated = DirectedBidirectedGraph(
                nodes=mutilated.nodes,
                directed=((a, b) for a, b in mutilated.directed if a not in x),
                bidirected=mutilated.bidirected,
            )
        elif rule == 3:
            mutilated = _cut_heads(mutilated, x - mutilated.directed_ancestors_reflexive(z))
        if not m_separated_sets(AcyclicDirectedBidirectedGraph(mutilated), x, y, w | z):
            return False
    return True
