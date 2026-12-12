"""Separating designs and causal search with bounded intervention sizes."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations, islice, permutations
from math import comb

from ._validation import node_positions, normalize_nodes, normalize_pair, normalize_seeds
from .active_design import PerfectInterventionState
from .chordal import chordal_elimination_forest
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .experimental_design import _chordal_coloring, find_minimum_cost_skeleton_design


def _validate_target_size(size: int) -> None:
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise GraphValidationError("max_target_size must be a positive integer")


def bounded_separating_system(
    nodes: Iterable[str], *, max_target_size: int,
) -> tuple[tuple[str, ...], ...]:
    """Separate every unordered vertex pair with size-limited experiments.

    Uses the balanced digit construction of Shanmugam et al. (2015),
    Lemma 1 and Theorem 1. Each digit contributes a target for each nonzero
    symbol. The radix is at least two, including when the cap exceeds the
    number of vertices. Experiments and their contents have deterministic order.
    """
    _validate_target_size(max_target_size)
    labels = normalize_nodes(nodes)
    n = len(labels)
    radix = max(2, (n + max_target_size - 1) // max_target_size)
    targets: list[tuple[str, ...]] = []
    width = 1
    while width < n:
        suffix_size = n % (width * radix)
        prefix_size = n - suffix_size
        suffix_run = (suffix_size + radix - 1) // radix
        partial_block = n - n % width
        buckets: list[list[str]] = [[] for _ in range(radix + 1)]
        for position, label in enumerate(labels):
            if position < prefix_size:
                digit = position // width % radix
            else:
                digit = (position - prefix_size) // suffix_run
                # Shift the unfinished block so it cannot repeat a complete label.
                if position >= partial_block:
                    digit += 1
            buckets[digit].append(label)
        targets.extend(tuple(bucket) for bucket in buckets[1:] if bucket)
        width *= radix
    return tuple(targets)


def bounded_chordal_intervention_targets(
    graph: EndpointMarkedGraph, *, max_target_size: int,
) -> tuple[tuple[str, ...], ...]:
    """Apply Lindgren et al. (2018), Algorithm 2, to a chordal skeleton.

    Color a minimum-cardinality vertex cover and split each color class into
    targets of at most the cap. Every skeleton edge is separated, and the
    total number of vertex interventions is minimum at unit vertex costs.
    The number of experiments can exceed the minimum.
    """
    _validate_target_size(max_target_size)
    design = find_minimum_cost_skeleton_design(graph)
    return tuple(
        group[start:start + max_target_size]
        for group in design.targets
        for start in range(0, len(group), max_target_size)
    )


@dataclass(frozen=True, slots=True)
class BoundedChordalSearchResult:
    """Executed target sets and the final perfect-intervention state."""

    targets: tuple[tuple[str, ...], ...]
    state: PerfectInterventionState


def _bichromatic_gain(
    vertex: str,
    colors: dict[str, int],
    neighbors: dict[str, frozenset[str]],
    target_colors: frozenset[int],
) -> int:
    branch_sizes: dict[int, list[int]] = {}
    for neighbor in neighbors[vertex]:
        color = colors[neighbor]
        if color in target_colors:
            continue
        # The undirected subgraph on two color classes is a forest. Each
        # neighbor starts a separate branch after deleting the candidate.
        pair = {color, colors[vertex]}
        seen = {vertex, neighbor}
        pending = [neighbor]
        while pending:
            for other in neighbors[pending.pop()]:
                if other not in seen and colors[other] in pair:
                    seen.add(other)
                    pending.append(other)
        branch_sizes.setdefault(color, []).append(len(seen) - 1)
    return sum(1 + sum(sizes) - max(sizes) for sizes in branch_sizes.values())


def bounded_chordal_intervention_search(
    state: PerfectInterventionState,
    observe_cut: Callable[[tuple[str, ...]], Iterable[tuple[str, str]]],
    *,
    max_target_size: int,
) -> BoundedChordalSearchResult:
    """Run the bounded chordal search of Shanmugam et al. (2015), Algorithm 1.

    Start from an undirected observational essential graph. Color its
    unresolved lines, separate the colors, and select vertices by their
    bichromatic tree scores. The oracle receives the chosen target tuple and
    returns every directed edge across its cut. Exact candidate updates give
    the interventional essential graph and require a bounded DAG class.
    A noninteger per-color quota in line 15 is rounded down to keep the cap.
    """
    if not isinstance(state, PerfectInterventionState):
        raise GraphValidationError("bounded chordal search requires a perfect-intervention state")
    _validate_target_size(max_target_size)
    if any(a_mark is not Mark.TAIL or b_mark is not Mark.TAIL
           for _, a_mark, _, b_mark in state.essential_graph.topology.edges):
        raise GraphValidationError("bounded chordal search requires an undirected initial essential graph")

    targets: list[tuple[str, ...]] = []
    while state.dag_count > 1:
        previous_count = state.dag_count
        skeleton = EndpointMarkedGraph(
            nodes=state.nodes,
            edges=(edge for edge in state.essential_graph.topology.edges
                   if edge[1] is edge[3] is Mark.TAIL),
        )
        colors = _chordal_coloring(chordal_elimination_forest(skeleton), set(skeleton.nodes))
        color_count = max(colors.values()) + 1
        color_cap = min(max_target_size, (color_count + 1) // 2)
        quota = max_target_size // color_cap
        names = tuple(map(str, range(color_count)))
        for target_colors in bounded_separating_system(names, max_target_size=color_cap):
            chosen_colors = frozenset(map(int, target_colors))
            topology = state.essential_graph.topology
            neighbors = {v: topology.undirected_neighbors(v) for v in topology.nodes}
            chosen: set[str] = set()
            for color in chosen_colors:
                scores = [
                    (_bichromatic_gain(v, colors, neighbors, chosen_colors), v)
                    for v in state.nodes if colors[v] == color
                ]
                scores.sort(key=lambda item: -item[0])
                chosen.update(v for score, v in scores[:quota] if score > 0)
            if chosen:
                target = tuple(v for v in state.nodes if v in chosen)
                state = state.observe((target,), (observe_cut(target),))
                targets.append(target)
        if state.dag_count == previous_count:
            raise GraphValidationError("bounded chordal search did not resolve an undirected edge")
    return BoundedChordalSearchResult(tuple(targets), state)


def uncovered_ordered_pairs(
    nodes: Iterable[str],
    *,
    targets: Iterable[str | Iterable[str]],
    required_pairs: Iterable[tuple[str, str]] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Check for an intervention on the first vertex that leaves the second untouched.

    Return the pairs without such an experiment. Omit `required_pairs` to
    check all distinct ordered vertex
    pairs in the supplied vertex order. This checks the combinatorial pair
    condition of Hyttinen, Eberhardt and Hoyer (2013).
    """
    labels = normalize_nodes(nodes)
    positions = node_positions(labels)
    if isinstance(targets, (str, bytes)):
        raise GraphValidationError("supply a collection of intervention target sets")
    try:
        experiments = iter(targets)
    except TypeError as error:
        raise GraphValidationError("intervention target sets must be iterable") from error
    memberships = dict.fromkeys(labels, 0)
    for i, target in enumerate(experiments):
        for label in normalize_seeds(positions, target):
            memberships[label] |= 1 << i
    pairs: Iterable[tuple[str, str]]
    if required_pairs is None:
        pairs = permutations(labels, 2)
    else:
        known = {
            normalize_pair(pair, positions, relation="required pairs") for pair in required_pairs
        }
        pairs = sorted(known, key=lambda pair: (positions[pair[0]], positions[pair[1]]))
    return tuple(
        (left, right) for left, right in pairs
        if not (memberships[left] & ~memberships[right])
    )


def minimum_ordered_pair_intervention_targets(
    nodes: Iterable[str],
) -> tuple[tuple[str, ...], ...]:
    """Build a minimum-count design for all ordered pairs, without a size cap.

    Hyttinen, Eberhardt and Hoyer (2013), Section 4.2: assign the vertices
    distinct middle-layer subsets of experiment indices and transpose those
    memberships into target sets. The minimum count follows from Sperner's
    theorem. Neither covariance conditions nor intervention faithfulness
    are checked by this combinatorial construction.
    """
    labels = normalize_nodes(nodes)
    if len(labels) < 2:
        return ()
    count = 2
    while comb(count, count // 2) < len(labels):
        count += 1
    memberships = islice(combinations(range(count), count // 2), len(labels))
    targets: list[list[str]] = [[] for _ in range(count)]
    for label, indices in zip(labels, memberships, strict=True):
        for index in indices:
            targets[index].append(label)
    return tuple(tuple(target) for target in targets)
