"""The two-pass PC-BK skeleton and orientation procedure of Schubert et al. (2026)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations
from types import MappingProxyType

from ._immutable import _ImmutableValue
from ._validation import node_positions, normalize_pair
from .conditional_independence import CIDomainError, CIOracle
from .endpoint_marked import EndpointMarkedGraph
from .meek import meek_closure
from .pc_stable import (
    _find_separator_at_order,
    _orient_pc_colliders,
    _pc_search_nodes,
    _pc_stable_skeleton,
)
from .pdag import BackgroundKnowledge, MPDAG, NoConsistentExtension, PDAG, PDAGDomainError


@dataclass(frozen=True, slots=True)
class PCBackgroundResult(_ImmutableValue):
    """An MPDAG and the CI separating sets used to orient its colliders."""

    graph: MPDAG
    separating_sets: Mapping[frozenset[str], tuple[str, ...]] = field(hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "separating_sets", MappingProxyType(dict(self.separating_sets)))


def pc_with_background_knowledge(
    nodes: Iterable[str],
    oracle: CIOracle,
    *,
    required_arrows: Iterable[tuple[str, str]] = (),
    adjacencies: Iterable[tuple[str, str]] = (),
    gaps: Iterable[tuple[str, str]] = (),
) -> PCBackgroundResult:
    """Run PC-BK (Algorithm 3) with a PC-stable first pass.

    Supplied direct arrows imply adjacency. Known gaps are excluded from
    possible-parent sets but are removed only after a separator is found
    in the second pass. The graph guarantees require exact CI for a
    causally sufficient faithful DAG and consistent direct-edge knowledge.
    An unresolved supplied gap raises CIDomainError.
    """
    ordered = _pc_search_nodes(nodes, oracle)
    positions = node_positions(ordered)
    arrows = tuple(normalize_pair(pair, positions, relation="required arrow")
                   for pair in required_arrows)
    present = frozenset(
        frozenset(normalize_pair(pair, positions, relation="known adjacency"))
        for pair in (*arrows, *adjacencies)
    )
    absent = frozenset(
        frozenset(normalize_pair(pair, positions, relation="known gap")) for pair in gaps
    )
    if present & absent:
        raise CIDomainError("a known gap cannot also be a known adjacency")
    required = frozenset(arrows)
    if any((b, a) in required for a, b in required):
        raise CIDomainError("opposite arrows conflict with the DAG assumption")

    forbidden = {
        a: frozenset(b for b in ordered
                     if (a, b) in required or frozenset((a, b)) in absent)
        for a in ordered
    }
    first = _pc_stable_skeleton(
        ordered, oracle, max_conditioning_size=None,
        protected_pairs=present | absent, forbidden_parents=forbidden,
    )
    graph = first.skeleton
    possible_parents = {
        a: tuple(b for b in ordered if graph.edge(a, b) is not None and b not in forbidden[a])
        for a in ordered
    }
    separators = dict(first.separating_sets)
    pending = [(a, b) for a, b in combinations(ordered, 2) if frozenset((a, b)) in absent]
    for size in range(len(ordered) - 1):
        unresolved = []
        for a, b in pending:
            given = _find_separator_at_order(oracle, a, b, possible_parents[a], size)
            if given is None:
                given = _find_separator_at_order(oracle, b, a, possible_parents[b], size)
            if given is None:
                unresolved.append((a, b))
            else:
                separators[frozenset((a, b))] = given
        pending = unresolved
        if not pending:
            break
    if pending:
        raise CIDomainError(f"no oracle separator was found for known gap {pending[0]!r}")

    skeleton = EndpointMarkedGraph(nodes=ordered, edges=(
        edge for edge in graph.edges if frozenset((edge[0], edge[2])) not in absent
    ))
    colliders = _orient_pc_colliders(skeleton, separators)
    result = meek_closure(PDAG.from_graph(colliders), knowledge=BackgroundKnowledge(required=arrows))
    if isinstance(result, NoConsistentExtension):
        raise PDAGDomainError("PC-BK orientation and supplied knowledge have no consistent extension")
    return PCBackgroundResult(result, separators)
