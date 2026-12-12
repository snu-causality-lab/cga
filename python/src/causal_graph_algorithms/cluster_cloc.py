"""CLOC observational signatures and guarded orientations for Markovian clusters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations
from types import MappingProxyType
from typing import Literal, TypeAlias

from ._immutable import _ImmutableValue
from .cluster_dag import ClusterPartition
from .conditional_independence import CachedCIOracle, CIDomainError, CIOracle, CIStatement
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .meek import meek_closure
from .oracle_skeleton_search import reduced_pc_oracle_skeleton
from .pdag import NoConsistentExtension, PDAG
from .separator_search import SearchBudgetExceeded


_Pair: TypeAlias = tuple[str, str]
_ArcKind: TypeAlias = Literal[
    "marginally_connecting", "conditionally_connecting", "never_connecting",
]


@dataclass(frozen=True, slots=True)
class ClusterIndependenceArc(_ImmutableValue):
    """CLOC's observed signature around the selected separator for an unshielded triple."""

    left: str
    middle: str
    right: str
    kind: _ArcKind


@dataclass(frozen=True, slots=True)
class CLOCOrientationCandidate(_ImmutableValue):
    """An arrow proposed by R0 or R5 and its exact change to a separating set."""

    source: str
    target: str
    rule: Literal["R0", "R5"]
    arc: ClusterIndependenceArc
    added: tuple[str, ...]
    applied: bool


@dataclass(frozen=True, slots=True)
class CLOCResult(_ImmutableValue):
    """Cluster skeleton, guarded directions and CI evidence in partition order."""

    graph: EndpointMarkedGraph
    separating_sets: Mapping[_Pair, tuple[str, ...]] = field(hash=False)
    independence_arcs: tuple[ClusterIndependenceArc, ...]
    oracle_queries: int
    orientation_candidates: tuple[CLOCOrientationCandidate, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "separating_sets", MappingProxyType(dict(self.separating_sets)))


def learn_cloc(
    partition: ClusterPartition, oracle: CIOracle, *, max_queries: int = 100_000,
) -> CLOCResult:
    """Learn the CLOC skeleton and a guarded set of orientations using an exact oracle.

    Each CI label represents its entire cluster. This assumes a causally
    sufficient, faithful micro-DAG and a partition with an acyclic directed
    quotient. The function selects a smallest separator, breaking ties in
    partition order, and reports the unshielded signatures in Algorithm 2 of
    Anand et al. (NeurIPS 2025).

    A global CI change can be caused by a micro-path outside the tested
    triplet. For partitions with multivariate clusters, the function applies
    R0 only to singleton centers and R5 only to leaves that individually change
    the oracle outcome in the reported conditioning context. The result
    records R0 proposals and R5 proposals from the tested neighbor subsets.
    Undirected edges in this restricted
    output may have identifiable directions. For all-singleton partitions the
    function applies standard Meek closure after R0. Budget exhaustion raises
    without a result.
    """
    if not isinstance(partition, ClusterPartition):
        raise CIDomainError("CLOC requires a ClusterPartition")
    if type(max_queries) is not int or max_queries < 0:
        raise CIDomainError("max_queries must be a nonnegative integer")
    if not callable(oracle):
        raise CIDomainError("a callable CI oracle is required")

    calls = 0

    def budgeted(statement: CIStatement) -> bool:
        nonlocal calls
        if calls == max_queries:
            raise SearchBudgetExceeded(f"CLOC exceeded max_queries={max_queries}")
        calls += 1
        return oracle(statement)

    cached = CachedCIOracle(budgeted, max_entries=max(1, max_queries))
    labels = partition.clusters
    skeleton = reduced_pc_oracle_skeleton(
        labels, cached, max_conditioning_size=max(0, len(labels) - 2), max_queries=max_queries,
    )
    separating_sets = {
        (left, right): skeleton.separating_sets[pair]
        for left, right in combinations(labels, 2)
        if (pair := frozenset((left, right))) in skeleton.separating_sets
    }

    neighbors: dict[str, set[str]] = {label: set() for label in labels}
    for left, _, right, _ in skeleton.skeleton.edges:
        neighbors[left].add(right)
        neighbors[right].add(left)

    arcs: list[ClusterIndependenceArc] = []
    for middle in labels:
        adjacent = tuple(label for label in labels if label in neighbors[middle])
        for left, right in combinations(adjacent, 2):
            if (left, right) not in separating_sets:
                continue
            separator = separating_sets[left, right]
            kind: _ArcKind
            if middle in separator:
                kind = "marginally_connecting"
            elif cached(CIStatement(left, right, (*separator, middle))):
                kind = "never_connecting"
            else:
                kind = "conditionally_connecting"
            arcs.append(ClusterIndependenceArc(left, middle, right, kind))

    candidates = []
    for arc in arcs:
        if arc.kind != "conditionally_connecting":
            continue
        # If the singleton center pointed to an endpoint, it would already
        # be in the ancestral moral graph and conditioning could only delete it.
        singleton = len(partition.members[arc.middle]) == 1
        for source in (arc.left, arc.right):
            candidates.append(CLOCOrientationCandidate(source, arc.middle, "R0", arc, (arc.middle,), singleton))

    singleton_partition = all(len(members) == 1 for members in partition.members.values())
    directed = {(c.source, c.target) for c in candidates if c.applied}
    if not singleton_partition:
        candidates.extend(_r5_candidates(labels, neighbors, arcs, separating_sets, cached, directed))
        directed.update((c.source, c.target) for c in candidates if c.applied)

    try:
        DAG.from_graph(DirectedBidirectedGraph(nodes=labels, directed=directed))
    except GraphValidationError as error:
        raise CIDomainError("CLOC found incompatible guarded orientations") from error

    graph = EndpointMarkedGraph(nodes=labels, edges=(
        (left, Mark.ARROW if (right, left) in directed else Mark.TAIL,
         right, Mark.ARROW if (left, right) in directed else Mark.TAIL)
        for left, _, right, _ in skeleton.skeleton.edges
    ))
    if singleton_partition:
        closure = meek_closure(PDAG.from_graph(graph))
        if isinstance(closure, NoConsistentExtension):
            raise CIDomainError("singleton CLOC orientations have no consistent DAG extension")
        graph = closure.topology

    return CLOCResult(graph, separating_sets, tuple(arcs), calls, tuple(candidates))


def _r5_candidates(
    labels: tuple[str, ...], neighbors: Mapping[str, set[str]], arcs: list[ClusterIndependenceArc],
    separators: Mapping[_Pair, tuple[str, ...]], oracle: CIOracle, r0_directions: set[_Pair],
) -> list[CLOCOrientationCandidate]:
    proposals = []
    for arc in arcs:
        if arc.kind == "marginally_connecting":
            continue
        left, middle, right = arc.left, arc.middle, arc.right
        separator = separators[left, right]
        pool = tuple(
            w for w in labels if w in neighbors[middle]
            and w not in (left, right, *separator)
            and w not in neighbors[left] and w not in neighbors[right]
            and (middle, w) not in r0_directions and (w, middle) not in r0_directions
        )
        for size in range(1, len(pool) + 1):
            for added in combinations(pool, size):
                if oracle(CIStatement(left, right, (*separator, *added))):
                    continue
                for w in added:
                    # If a leaf W pointed into its sole neighbor, W would be
                    # exogenous as a block. Adding the whole block to the
                    # conditioning set could create no outside moral adjacency.
                    without_w = tuple(v for v in added if v != w)
                    apply = len(neighbors[w]) == 1 and oracle(CIStatement(left, right, (*separator, *without_w)))
                    proposals.append(CLOCOrientationCandidate(middle, w, "R5", arc, added, apply))
    return proposals
