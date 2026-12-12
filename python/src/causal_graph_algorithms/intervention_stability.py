"""Graphical stability in active invariant causal prediction."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from ._validation import node_positions, normalize_seeds, require_vertex
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .errors import GraphValidationError
from .separation import d_separated_sets
from .separator_search import SearchBudgetExceeded


@dataclass(frozen=True, slots=True)
class InterventionStability:
    """Stable predictor sets, exact inclusion ratios and the ratio filter."""

    stable_sets: tuple[tuple[str, ...], ...]
    ratios: tuple[tuple[str, Fraction], ...]
    ratio_candidates: tuple[str, ...]


def intervention_stability(
    graph: DAG,
    outcome: str,
    *,
    regimes: Iterable[str | Iterable[str]],
    max_subsets: int = 100_000,
) -> InterventionStability:
    """Compute the graphical stable sets of Gamella–Heinze-Deml (2020).

    Each supplied regime declares the children of one active exogenous
    intervention source. Empty regimes contribute no source. All other
    system vertices are eligible predictors. A predictor set is stable if
    it d-separates the outcome from all sources. The ratio filter retains
    vertices with ratio at least one half, as in §4's population rule.
    Empirical invariance testing is a separate statistical operation.
    """
    if not isinstance(graph, DAG):
        raise GraphValidationError("intervention stability requires a DAG with observed system vertices")
    if isinstance(regimes, (str, bytes)):
        raise GraphValidationError("regimes must be a collection of intervention target sets")
    if type(max_subsets) is not int or max_subsets < 0:
        raise GraphValidationError("max_subsets must be a nonnegative integer")
    topology = graph.topology
    positions = node_positions(topology.nodes)
    require_vertex(positions, outcome)
    try:
        targets = tuple(normalize_seeds(positions, regime) for regime in regimes)
    except TypeError as error:
        raise GraphValidationError("regimes must be a collection of intervention target sets") from error
    if any(outcome in regime for regime in targets):
        raise GraphValidationError("intervention regimes must exclude the outcome")
    predictors = tuple(vertex for vertex in topology.nodes if vertex != outcome)
    if 1 << len(predictors) > max_subsets:
        raise SearchBudgetExceeded("stable-set enumeration exceeds max_subsets")

    sources: list[str] = []
    arrows = set(topology.directed)
    index = 0
    for regime in (regime for regime in targets if regime):
        while f"@I{index}" in positions:
            index += 1
        source = f"@I{index}"
        index += 1
        sources.append(source)
        arrows.update((source, vertex) for vertex in regime)

    augmented = DAG.from_graph(DirectedBidirectedGraph(
        nodes=(*topology.nodes, *sources), directed=arrows,
    ))
    stable = tuple(
        selected for size in range(len(predictors) + 1) for selected in combinations(predictors, size)
        if not sources or d_separated_sets(augmented, sources, outcome, selected)
    )
    counts = dict.fromkeys(predictors, 0)
    for selected in stable:
        for vertex in selected:
            counts[vertex] += 1
    ratios = tuple((vertex, Fraction(count, len(stable))) for vertex, count in counts.items())
    return InterventionStability(stable, ratios, tuple(v for v, ratio in ratios if ratio >= Fraction(1, 2)))
