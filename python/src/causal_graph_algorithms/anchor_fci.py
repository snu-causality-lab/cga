"""Anchor selection, adjacency search, and prescribed marks from AnchorFCI."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from ._immutable import _ImmutableValue
from ._validation import node_positions, normalize_nodes, normalize_pair, normalize_seeds
from .conditional_independence import CachedCIOracle, CIDomainError, CIOracle, CIStatement
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .pc_stable import PCStableSkeleton, _pc_stable_skeleton, pc_stable_skeleton
from .separator_search import SearchBudgetExceeded


@dataclass(frozen=True, slots=True)
class AnchorFCITripleVote(_ImmutableValue):
    """Distinct separators proposed by either endpoint's adjacency set."""

    triple: tuple[str, str, str]
    separating_set_count: int
    middle_count: int

    @property
    def classification(self) -> Literal["collider", "noncollider", "ambiguous"]:
        middle_count = 2 * self.middle_count
        if middle_count < self.separating_set_count:
            return "collider"
        if middle_count > self.separating_set_count:
            return "noncollider"
        return "ambiguous"


@dataclass(frozen=True, slots=True)
class AnchorFCIGraphStage(_ImmutableValue):
    """AnchorFCI's retained anchors, two adjacency searches, and seeded marks."""

    anchors: tuple[str, ...]
    screening_skeleton: PCStableSkeleton
    skeleton: PCStableSkeleton
    votes: tuple[AnchorFCITripleVote, ...]
    graph: EndpointMarkedGraph
    oracle_queries: int


def _majority_votes(
    skeleton: EndpointMarkedGraph, oracle: CIOracle, max_conditioning_size: int | None,
) -> tuple[AnchorFCITripleVote, ...]:
    neighbors: dict[str, set[str]] = {vertex: set() for vertex in skeleton.nodes}
    for left, _, right, _ in skeleton.edges:
        neighbors[left].add(right)
        neighbors[right].add(left)
    positions = node_positions(skeleton.nodes)
    votes: list[AnchorFCITripleVote] = []
    for left, right in combinations(skeleton.nodes, 2):
        middles = neighbors[left] & neighbors[right]
        if right in neighbors[left] or not middles:
            continue
        tested: set[tuple[str, ...]] = set()
        separators: list[tuple[str, ...]] = []
        for endpoint in (left, right):
            pool = tuple(sorted(neighbors[endpoint], key=positions.__getitem__))
            cap = len(pool) if max_conditioning_size is None else min(len(pool), max_conditioning_size)
            for size in range(cap + 1):
                for given in combinations(pool, size):
                    if given in tested:
                        continue
                    tested.add(given)
                    if oracle(CIStatement(left, right, given)):
                        separators.append(given)
        for middle in sorted(middles, key=positions.__getitem__):
            votes.append(AnchorFCITripleVote(
                (left, middle, right), len(separators), sum(middle in given for given in separators),
            ))
    return tuple(votes)


def anchor_fci_graph_stage(
    nodes: Iterable[str],
    oracle: CIOracle,
    *,
    anchor_candidates: str | Iterable[str],
    targets: str | Iterable[str],
    associated_pairs: Iterable[tuple[str, str]] | None = None,
    max_conditioning_size: int | None = None,
    max_queries: int = 100_000,
) -> AnchorFCIGraphStage:
    """Run three graph stages of Ribeiro et al. (2024), Section 2.4.2.

    The caller supplies disjoint groups covering the observed variables. The
    graph stages assume no selection variables and no target is an ancestor
    of an anchor candidate. A candidate
    survives if it has a supplied associated pair and participates in a strict
    majority unshielded-triple decision on the preliminary PC-stable skeleton.
    Each pair is ordered ``(candidate, target)``. With no association list,
    the oracle's marginal dependence decisions supply the associations.

    Both adjacency searches and majority votes honor ``max_conditioning_size``.
    The second search uses only targets and retained anchors, with targets
    excluded from conditioning pools for retained-anchor pairs. The output
    graph places the known arrowheads at targets on surviving cross-group
    adjacencies and leaves other endpoints as circles. The votes are evidence
    from the screening stage, where ties and zero separators are ambiguous.
    Downstream RFCI tests and orientation propagation are separate phases.
    The query budget counts distinct Boolean oracle calls across all stages.
    """
    if isinstance(nodes, (str, bytes, set, frozenset)):
        raise CIDomainError("nodes must be an ordered iterable of labels")
    if not callable(oracle):
        raise CIDomainError("a callable CI oracle is required")
    if type(max_queries) is not int or max_queries < 0:
        raise CIDomainError("max_queries must be a nonnegative integer")
    try:
        labels = normalize_nodes(nodes)
        positions = node_positions(labels)
        candidates = normalize_seeds(positions, anchor_candidates)
        target_set = normalize_seeds(positions, targets)
        pairs = None if associated_pairs is None else tuple(
            normalize_pair(pair, positions, relation="association") for pair in associated_pairs
        )
    except GraphValidationError as error:
        raise CIDomainError(str(error)) from error
    if candidates & target_set:
        raise CIDomainError("anchor candidates and targets must be disjoint")
    if not target_set or candidates | target_set != set(labels):
        raise CIDomainError("anchor candidates and nonempty targets must cover the nodes")
    if pairs is not None and any(anchor not in candidates or target not in target_set for anchor, target in pairs):
        raise CIDomainError("an associated pair must have an anchor candidate and a target, in that order")

    queries = 0

    def limited_oracle(statement: CIStatement, /) -> bool:
        nonlocal queries
        if queries == max_queries:
            raise SearchBudgetExceeded(f"AnchorFCI exceeded max_queries={max_queries}")
        queries += 1
        return oracle(statement)

    cached = CachedCIOracle(limited_oracle, max_entries=max(1, max_queries))
    screening = pc_stable_skeleton(labels, cached, max_conditioning_size=max_conditioning_size)
    votes = _majority_votes(screening.skeleton, cached, max_conditioning_size)
    if pairs is None:
        associated = {
            anchor for anchor in labels if anchor in candidates and any(
                not cached(CIStatement(anchor, target)) for target in labels if target in target_set
            )
        }
    else:
        associated = {anchor for anchor, _ in pairs}
    unambiguous = {vertex for vote in votes if vote.classification != "ambiguous" for vertex in vote.triple}
    retained = tuple(vertex for vertex in labels if vertex in associated & unambiguous)
    retained_set = frozenset(retained)
    graph_nodes = tuple(vertex for vertex in labels if vertex in target_set or vertex in retained_set)
    forbidden = {frozenset((left, right)): target_set for left, right in combinations(retained, 2)}
    skeleton = _pc_stable_skeleton(
        graph_nodes, cached, max_conditioning_size=max_conditioning_size, forbidden_conditioning_by_pair=forbidden,
    )
    graph = EndpointMarkedGraph(
        nodes=graph_nodes,
        edges=(
            (left, Mark.ARROW if left in target_set and right in retained_set else Mark.CIRCLE,
             right, Mark.ARROW if right in target_set and left in retained_set else Mark.CIRCLE)
            for left, _, right, _ in skeleton.skeleton.edges
        ),
    )
    return AnchorFCIGraphStage(retained, screening, skeleton, votes, graph, queries)
