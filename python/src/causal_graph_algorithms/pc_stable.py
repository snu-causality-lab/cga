"""The ordered adjacency search of Colombo and Maathuis's PC-stable."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations
from types import MappingProxyType

from ._immutable import _ImmutableValue
from ._validation import node_positions, normalize_nodes
from .conditional_independence import CIDomainError, CIOracle, CIStatement
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError


@dataclass(frozen=True, slots=True)
class PCStableSkeleton(_ImmutableValue):
    """The undirected skeleton and a separating set for each deleted pair."""

    skeleton: EndpointMarkedGraph
    separating_sets: Mapping[frozenset[str], tuple[str, ...]] = field(hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "separating_sets", MappingProxyType(dict(self.separating_sets)))


def pc_stable_skeleton(
    nodes: Iterable[str],
    oracle: CIOracle,
    *,
    max_conditioning_size: int | None = None,
) -> PCStableSkeleton:
    """Search the skeleton by Colombo–Maathuis (2014), Algorithm 4.1.

    The oracle gives a fixed Boolean decision for each CI statement. The
    vertex order breaks ties between separating sets. By default, the
    adjacency search continues until no further conditioning size is
    eligible. A nonnegative limit includes that size and returns the
    resulting partial skeleton.
    """
    return _pc_stable_skeleton(nodes, oracle, max_conditioning_size=max_conditioning_size)


def _pc_search_nodes(nodes: Iterable[str], oracle: CIOracle) -> tuple[str, ...]:
    if isinstance(nodes, (str, bytes, set, frozenset)):
        raise CIDomainError("nodes must be an ordered iterable of labels")
    try:
        ordered = normalize_nodes(nodes)
    except GraphValidationError as error:
        raise CIDomainError(str(error)) from error
    if not callable(oracle):
        raise CIDomainError("a callable CI oracle is required")
    return ordered


def _find_separator_at_order(
    oracle: CIOracle, left: str, right: str, candidates: Iterable[str], size: int,
) -> tuple[str, ...] | None:
    for given in combinations(candidates, size):
        answer = oracle(CIStatement(left, right, given))
        if type(answer) is not bool:
            raise CIDomainError("a CI oracle must return bool for every tested statement")
        if answer:
            return given
    return None


def _orient_pc_colliders(
    skeleton: EndpointMarkedGraph,
    separating_sets: Mapping[frozenset[str], tuple[str, ...]],
) -> EndpointMarkedGraph:
    """Orient a head at the center of each eligible unshielded triple."""
    neighbors: dict[str, list[str]] = {node: [] for node in skeleton.nodes}
    for left, _, right, _ in skeleton.edges:
        neighbors[left].append(right)
        neighbors[right].append(left)
    heads: set[tuple[str, str]] = set()
    for middle, adjacent in neighbors.items():
        for left, right in combinations(adjacent, 2):
            endpoints = frozenset((left, right))
            if skeleton.edge(left, right) is None and middle not in separating_sets[endpoints]:
                heads.update(((middle, left), (middle, right)))
    return EndpointMarkedGraph(nodes=skeleton.nodes, edges=(
        (a, Mark.ARROW if (a, b) in heads else Mark.TAIL,
         b, Mark.ARROW if (b, a) in heads else Mark.TAIL)
        for a, _, b, _ in skeleton.edges
    ))


def _pc_stable_skeleton(
    nodes: Iterable[str],
    oracle: CIOracle,
    *,
    max_conditioning_size: int | None,
    forbidden_conditioning_by_pair: Mapping[frozenset[str], frozenset[str]] | None = None,
    protected_pairs: frozenset[frozenset[str]] = frozenset(),
    forbidden_parents: Mapping[str, frozenset[str]] | None = None,
) -> PCStableSkeleton:
    ordered = _pc_search_nodes(nodes, oracle)
    if max_conditioning_size is not None and (
        type(max_conditioning_size) is not int or max_conditioning_size < 0
    ):
        raise CIDomainError("max_conditioning_size must be a nonnegative integer or None")

    positions = node_positions(ordered)
    adjacent = {v: set(ordered) - {v} for v in ordered}
    separating_sets: dict[frozenset[str], tuple[str, ...]] = {}
    size = 0
    while (max_conditioning_size is None or size <= max_conditioning_size) and any(
        len(neighbors) > size for neighbors in adjacent.values()
    ):
        frozen = {
            vertex: tuple(sorted(neighbors, key=positions.__getitem__))
            for vertex, neighbors in adjacent.items()
        }
        for left, neighbors in frozen.items():
            if len(neighbors) <= size:
                continue
            for right in neighbors:
                if right not in adjacent[left]:
                    continue
                pair = frozenset((left, right))
                if pair in protected_pairs:
                    continue
                forbidden = (
                    forbidden_conditioning_by_pair.get(pair, frozenset())
                    if forbidden_conditioning_by_pair is not None
                    else frozenset()
                )
                if forbidden_parents is not None:
                    forbidden |= forbidden_parents[left]
                candidates = (v for v in neighbors if v != right and v not in forbidden)
                given = _find_separator_at_order(oracle, left, right, candidates, size)
                if given is not None:
                    adjacent[left].remove(right)
                    adjacent[right].remove(left)
                    separating_sets[pair] = given
        size += 1

    skeleton = EndpointMarkedGraph(
        nodes=ordered,
        edges=(
            (left, Mark.TAIL, right, Mark.TAIL)
            for left, right in combinations(ordered, 2)
            if right in adjacent[left]
        ),
    )
    return PCStableSkeleton(skeleton, separating_sets)
