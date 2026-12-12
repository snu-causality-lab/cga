"""Cluster DAG structure, separation and observational ID (Anand et al., 2023)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypeAlias, final

from ._immutable import _ImmutableValue
from ._validation import node_positions, normalize_nodes
from .conditional_independence import CIDomainError, CIOracle, CIScope, CIStatement
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .errors import GraphValidationError
from .identification import IdentificationResult, identify_causal_effect
from .separation import m_separated_sets


_MicroGraph: TypeAlias = DAG | AcyclicDirectedBidirectedGraph
_Labels: TypeAlias = str | Iterable[str]
_Edge: TypeAlias = tuple[str, str]


@final
@dataclass(frozen=True, slots=True, init=False)
class ClusterPartition(_ImmutableValue):
    """An ordered partition into named, disjoint nonempty blocks of variables."""

    blocks: tuple[tuple[str, tuple[str, ...]], ...]
    members: Mapping[str, tuple[str, ...]] = field(compare=False, hash=False, repr=False)
    _cluster_by_vertex: Mapping[str, str] = field(compare=False, hash=False, repr=False)

    def __init__(self, members: Mapping[str, _Labels]) -> None:
        if not isinstance(members, Mapping):
            raise GraphValidationError("a cluster partition requires a mapping of labels to members")
        clusters = normalize_nodes(members)
        blocks: dict[str, tuple[str, ...]] = {}
        owner: dict[str, str] = {}
        for cluster in clusters:
            supplied = members[cluster]
            block = normalize_nodes((supplied,) if isinstance(supplied, str) else supplied)
            if not block:
                raise GraphValidationError(f"cluster {cluster!r} is empty")
            if isinstance(supplied, (set, frozenset)):
                block = tuple(sorted(block))
            for vertex in block:
                if vertex in owner:
                    raise GraphValidationError(f"vertex {vertex!r} belongs to more than one cluster")
                owner[vertex] = cluster
            blocks[cluster] = block
        object.__setattr__(self, "blocks", tuple(blocks.items()))
        object.__setattr__(self, "members", MappingProxyType(blocks))
        object.__setattr__(self, "_cluster_by_vertex", MappingProxyType(owner))

    @property
    def clusters(self) -> tuple[str, ...]:
        """Cluster labels in mapping order."""
        return tuple(self.members)

    @property
    def vertices(self) -> tuple[str, ...]:
        """Individual variable labels in block order."""
        return tuple(self._cluster_by_vertex)

    def cluster_of(self, vertex: str) -> str:
        """Return the unique cluster containing a named individual variable."""
        if not isinstance(vertex, str) or vertex not in self._cluster_by_vertex:
            raise GraphValidationError(f"unknown vertex in cluster partition: {vertex!r}")
        return self._cluster_by_vertex[vertex]


def cluster_ci_oracle(partition: ClusterPartition, micro_oracle: CIOracle) -> CIOracle:
    """Expand whole-cluster CI statements before querying a variable-level oracle."""
    if not isinstance(partition, ClusterPartition) or not callable(micro_oracle):
        raise CIDomainError("cluster CI requires a partition and a callable micro-level oracle")
    scope = CIScope(partition.clusters)

    def ask(statement: CIStatement, /) -> bool:
        scope.validate(statement)
        left, right, given = (
            tuple(vertex for cluster in role for vertex in partition.members[cluster])
            for role in (statement.left, statement.right, statement.given)
        )
        answer = micro_oracle(CIStatement(left, right, given))
        if type(answer) is not bool:
            raise CIDomainError("an exact micro-level CI oracle must return bool")
        return answer

    return ask


@final
@dataclass(frozen=True, slots=True)
class ClusterDAG(_ImmutableValue):
    """A C-DAG with joint-variable clusters and acyclic directed edges."""

    partition: ClusterPartition
    graph: AcyclicDirectedBidirectedGraph

    def __post_init__(self) -> None:
        if not isinstance(self.partition, ClusterPartition) or not isinstance(
            self.graph, AcyclicDirectedBidirectedGraph,
        ):
            raise GraphValidationError("a C-DAG requires a cluster partition and an acyclic mixed graph")
        nodes = self.partition.clusters
        topology = self.graph.topology
        if set(topology.nodes) != set(nodes):
            raise GraphValidationError("C-DAG vertices must match the cluster partition")
        if topology.nodes != nodes:
            ordered = DirectedBidirectedGraph(nodes=nodes, directed=topology.directed, bidirected=topology.bidirected)
            object.__setattr__(self, "graph", AcyclicDirectedBidirectedGraph.from_graph(ordered))

    @property
    def topology(self) -> DirectedBidirectedGraph:
        return self.graph.topology

    @classmethod
    def from_edges(
        cls,
        partition: ClusterPartition,
        *,
        directed: Iterable[_Edge] = (),
        bidirected: Iterable[_Edge] = (),
    ) -> ClusterDAG:
        """Construct a C-DAG from edges over the given cluster labels."""
        if not isinstance(partition, ClusterPartition):
            raise GraphValidationError("a C-DAG requires a cluster partition")
        topology = DirectedBidirectedGraph(nodes=partition.clusters, directed=directed, bidirected=bidirected)
        return cls(partition, AcyclicDirectedBidirectedGraph.from_graph(topology))


def _micro_topology(graph: _MicroGraph) -> DirectedBidirectedGraph:
    if not isinstance(graph, (DAG, AcyclicDirectedBidirectedGraph)):
        raise GraphValidationError("C-DAG projection and compatibility require a validated DAG or ADMG")
    return graph.topology


def _cluster_topology(topology: DirectedBidirectedGraph, partition: ClusterPartition) -> DirectedBidirectedGraph:
    def cross_cluster(edges: Iterable[_Edge]) -> set[_Edge]:
        projected = {(partition.cluster_of(a), partition.cluster_of(b)) for a, b in edges}
        return {(a, b) for a, b in projected if a != b}

    nodes = partition.clusters
    positions = node_positions(nodes)
    bidirected = {
        (a, b) if positions[a] < positions[b] else (b, a)
        for a, b in cross_cluster(topology.bidirected)
    }
    return DirectedBidirectedGraph(nodes=nodes, directed=cross_cluster(topology.directed), bidirected=bidirected)


def project_cluster_dag(graph: _MicroGraph, partition: ClusterPartition) -> ClusterDAG:
    """Project a complete partition by Anand et al. (2023), Definition 1.

    Each edge records at least one edge of that type between distinct
    clusters. A cycle in the projected directed edges makes the partition
    inadmissible for the supplied graph.
    """
    topology = _micro_topology(graph)
    if not isinstance(partition, ClusterPartition) or set(partition.vertices) != set(topology.nodes):
        raise GraphValidationError("the cluster partition must cover exactly the micrograph's vertices")
    return ClusterDAG(partition, AcyclicDirectedBidirectedGraph.from_graph(_cluster_topology(topology, partition)))


def _require_cluster_dag(graph: ClusterDAG) -> None:
    if not isinstance(graph, ClusterDAG):
        raise GraphValidationError("a validated C-DAG is required")


def cluster_dag_is_compatible(graph: _MicroGraph, clustered: ClusterDAG) -> bool:
    """Test exact agreement of the induced cross-cluster edges by type."""
    topology = _micro_topology(graph)
    _require_cluster_dag(clustered)
    partition = clustered.partition
    return set(partition.vertices) == set(topology.nodes) and _cluster_topology(topology, partition) == clustered.topology


def cluster_m_separated(
    graph: ClusterDAG,
    left: _Labels,
    right: _Labels,
    given: _Labels = (),
) -> bool:
    """Check separation of sets of whole clusters (Anand et al., Theorem 1).

    Separation holds in every compatible micrograph. A nonseparation
    result means that some compatible micrograph d-connects these sets.
    """
    _require_cluster_dag(graph)
    return m_separated_sets(graph.graph, left, right, given)


def identify_cluster_causal_effect(
    graph: ClusterDAG,
    *,
    outcomes: _Labels,
    interventions: _Labels = (),
) -> IdentificationResult:
    """Apply observational ID to a whole-cluster effect (Anand et al., Theorem 6).

    Each cluster label in the query and returned formula denotes the joint
    vector of its member variables. In the paper's causal Bayesian network
    model the formula holds across compatible micrographs. A hedge shows
    the effect is not identified with only the supplied cluster knowledge.
    """
    _require_cluster_dag(graph)
    return identify_causal_effect(graph.graph, outcomes=outcomes, interventions=interventions)
