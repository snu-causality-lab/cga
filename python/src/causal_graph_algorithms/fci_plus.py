"""FCI+ oracle skeleton search using hierarchies of known separating sets."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations

from ._validation import node_positions, normalize_seeds
from .conditional_independence import CachedCIOracle, CIDomainError, CIOracle, CIStatement
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .oracle_skeleton_search import _budget, _line_graph, _ordered_nodes
from .pag import orient_fci_skeleton
from .pc_stable import PCStableSkeleton, pc_stable_skeleton


@dataclass(frozen=True, slots=True)
class FCIPlusSkeleton:
    """The PC-stable and refined skeletons and the order of D-sep deletions."""

    initial: PCStableSkeleton
    initial_augmented: EndpointMarkedGraph
    refined: PCStableSkeleton
    dsep_links: tuple[tuple[str, str], ...]
    oracle_queries: int

    def orient(self) -> EndpointMarkedGraph:
        """Apply Zhang's FCI orientations to the refined skeleton and sepsets."""
        graph = self.refined.skeleton
        circles = EndpointMarkedGraph(nodes=graph.nodes, edges=(
            (a, Mark.CIRCLE, b, Mark.CIRCLE) for a, _, b, _ in graph.edges
        ))
        return orient_fci_skeleton(circles, separating_sets={
            (a, b): self.refined.separating_sets[frozenset((a, b))]
            for a, b in combinations(graph.nodes, 2)
            if frozenset((a, b)) in self.refined.separating_sets
        })


def _hierarchy(
    seed: frozenset[str], separating_sets: Mapping[frozenset[str], tuple[str, ...]],
) -> set[str]:
    reached = set(seed)
    while True:
        size = len(reached)
        for pair, separator in separating_sets.items():
            if pair <= reached:
                reached.update(separator)
        if len(reached) == size:
            return reached


def dsep_hierarchy(record: PCStableSkeleton, seed: str | Iterable[str]) -> tuple[str, ...]:
    """Close the seed under recorded separators (Claassen et al., Definition 5).

    The result includes the seed and follows the skeleton's vertex order.
    The closure uses only the CI records supplied by the caller.
    """
    if not isinstance(record, PCStableSkeleton):
        raise GraphValidationError("the hierarchy requires a skeleton with separating sets")
    labels = record.skeleton.nodes
    reached = _hierarchy(normalize_seeds(node_positions(labels), seed), record.separating_sets)
    return tuple(v for v in labels if v in reached)


def _adjacencies(
    labels: tuple[str, ...], edges: Iterable[tuple[str, str]],
) -> dict[str, set[str]]:
    neighbors: dict[str, set[str]] = {v: set() for v in labels}
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def _augment(
    labels: tuple[str, ...], edges: list[tuple[str, str]], neighbors: dict[str, set[str]],
    separating_sets: Mapping[frozenset[str], tuple[str, ...]], oracle: CIOracle,
) -> EndpointMarkedGraph:
    arrows: set[tuple[str, str]] = set()
    for a, b in combinations(labels, 2):
        separator = separating_sets.get(frozenset((a, b)))
        if separator is None:
            continue
        base = frozenset((a, b, *separator))
        for extra in labels:
            if extra in base:
                continue
            incident = base & neighbors[extra]
            if incident and not oracle(CIStatement(a, b, (*separator, extra))):
                # Lemma 2(1): extra is a nonancestor of each vertex in base.
                arrows.update((extra, v) for v in incident)
    return EndpointMarkedGraph(nodes=labels, edges=(
        (a, Mark.ARROW if (a, b) in arrows else Mark.CIRCLE,
         b, Mark.ARROW if (b, a) in arrows else Mark.CIRCLE)
        for a, b in edges
    ))


def _seeds(pool: tuple[str, ...], cap: int) -> Iterator[tuple[str, ...]]:
    for size in range(min(cap, len(pool)) + 1):
        yield from combinations(pool, size)


def _find_separator(
    labels: tuple[str, ...], a: str, b: str, neighbors: dict[str, set[str]],
    separating_sets: Mapping[frozenset[str], tuple[str, ...]], oracle: CIOracle,
    max_degree: int, charge_candidate: Callable[[], None],
) -> tuple[str, ...] | None:
    left = tuple(v for v in labels if v != b and v in neighbors[a])
    right = tuple(v for v in labels if v != a and v in neighbors[b])
    seen: set[tuple[str, ...]] = set()
    for from_left in _seeds(left, max_degree):
        for from_right in _seeds(right, max_degree):
            charge_candidate()
            reached = _hierarchy(frozenset((a, b, *from_left, *from_right)), separating_sets)
            given = tuple(v for v in labels if v in reached and v not in (a, b))
            if given in seen:
                continue
            seen.add(given)
            if oracle(CIStatement(a, b, given)):
                return given
    return None


def _shrink(oracle: CIOracle, a: str, b: str, given: tuple[str, ...]) -> tuple[str, ...]:
    while True:
        for vertex in given:
            reduced = tuple(v for v in given if v != vertex)
            if oracle(CIStatement(a, b, reduced)):
                given = reduced
                break
        else:
            return given


def fci_plus_oracle_skeleton(
    nodes: Iterable[str], oracle: CIOracle, *, max_degree: int,
    max_queries: int = 100_000, max_candidates: int = 100_000,
) -> FCIPlusSkeleton:
    """Run the hierarchy-based search of Claassen et al. (UAI 2013), Algorithm 2.

    Supply a faithful CI oracle for a maximal ancestral graph without
    selection and a bound on its maximum degree. The observed labels set the
    search order. PC-stable supplies the initial adjacency search. The
    augmented graph marks nonancestors identified by single-node additions
    to conditioning sets. Every bidirected edge is considered, which covers
    the middle edge of the more selective pattern in Lemma 4. Either side's
    adjacent seed subset may be empty. A newly found separator is reduced
    by single-vertex deletions, then augmentation and the search restart.

    ``max_queries`` counts distinct CI oracle calls, including adjacency
    search and augmentation. ``max_candidates`` counts seed subset pairs,
    including those that lead to a duplicate hierarchy. Exhausting either
    budget raises an exception. Completeness requires the oracle and degree
    assumptions. The search cannot verify those from its finite trace.

    Source: https://proceedings.mlr.press/r11/claassen13a.html
    """
    labels = _ordered_nodes(nodes)
    if type(max_degree) is not int or max_degree < 0:
        raise GraphValidationError("max_degree must be a nonnegative integer")
    if not callable(oracle):
        raise CIDomainError("a callable CI oracle is required")
    charge_query = _budget(max_queries, "max_queries")
    charge_candidate = _budget(max_candidates, "max_candidates")

    def evaluate(statement: CIStatement) -> bool:
        charge_query()
        return oracle(statement)

    cached = CachedCIOracle(evaluate, max_entries=max(1, max_queries))
    initial = pc_stable_skeleton(labels, cached, max_conditioning_size=max_degree)
    edges = [(a, b) for a, _, b, _ in initial.skeleton.edges]
    neighbors = _adjacencies(labels, edges)
    separating_sets = dict(initial.separating_sets)
    initial_augmented = augmented = _augment(labels, edges, neighbors, separating_sets, cached)
    removed = []
    while True:
        for a, am, b, bm in augmented.edges:
            if am is not Mark.ARROW or bm is not Mark.ARROW:
                continue
            given = _find_separator(
                labels, a, b, neighbors, separating_sets, cached, max_degree, charge_candidate,
            )
            if given is None:
                continue
            separating_sets[frozenset((a, b))] = _shrink(cached, a, b, given)
            edges.remove((a, b))
            neighbors[a].remove(b)
            neighbors[b].remove(a)
            removed.append((a, b))
            augmented = _augment(labels, edges, neighbors, separating_sets, cached)
            break
        else:
            refined = PCStableSkeleton(_line_graph(labels, edges), separating_sets)
            return FCIPlusSkeleton(initial, initial_augmented, refined, tuple(removed), cached.calls)
