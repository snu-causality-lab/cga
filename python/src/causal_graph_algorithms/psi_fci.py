"""Oracle Ψ-FCI for unknown soft intervention targets."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import chain, combinations
from math import comb
from types import MappingProxyType

from ._validation import normalize_nodes
from .conditional_independence import CIDomainError, CIOracle, CIStatement
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError, PAGDomainError
from .pag import _CAUSAL_RULES, _OrientationConflict, _PAGState, _r0, _saturate
from .separator_search import SearchBudgetExceeded
from .soft_intervention import _comparison_names


@dataclass(frozen=True, slots=True)
class PsiFCIResult:
    """Algorithm 1's three graph stages and the augmented-graph separators."""

    skeleton: EndpointMarkedGraph
    collider_graph: EndpointMarkedGraph
    graph: EndpointMarkedGraph
    comparison_nodes: Mapping[str, tuple[int, int]] = field(hash=False)
    separating_sets: Mapping[frozenset[str], tuple[str, ...]] = field(hash=False)
    oracle_queries: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "comparison_nodes", MappingProxyType(dict(self.comparison_nodes)))
        object.__setattr__(self, "separating_sets", MappingProxyType(dict(self.separating_sets)))


def learn_psi_fci(
    nodes: Iterable[str],
    ci_oracle: CIOracle,
    invariance_oracle: Callable[[int, int, str, tuple[str, ...]], bool],
    *,
    regime_count: int,
    max_queries: int = 100_000,
    max_pairs: int = 100_000,
) -> PsiFCIResult:
    """Run Jaber et al. (2020), Algorithm 1, with exact oracles and no selection.

    The CI oracle answers observed-variable statements in one fixed regime.
    The invariance oracle receives (i, j, y, given) with zero-based regime
    positions i < j and returns whether the conditional laws of y given
    the observed set agree across the regimes. Supply answers from the
    paper's c-faithful soft-intervention model.

    Each regime pair gets a distinct comparison vertex. Separators in the
    result are for the augmented graph and can contain comparison vertices.
    The final raw endpoint graph is a Ψ-PAG under the source assumptions.
    Outward comparison marks describe augmented MAG adjacencies. The method
    does not infer a list of manipulated variables.

    Both limits raise SearchBudgetExceeded instead of returning partial
    results. max_queries counts oracle calls across both oracles, and
    max_pairs bounds the number of pairs in the augmented vertex set.
    """
    if isinstance(nodes, (str, bytes, set, frozenset)):
        raise CIDomainError("nodes must be an ordered iterable of labels")
    try:
        observed = normalize_nodes(nodes)
    except GraphValidationError as error:
        raise CIDomainError(str(error)) from error
    if not observed:
        raise CIDomainError("provide at least one observed vertex")
    if not callable(ci_oracle) or not callable(invariance_oracle):
        raise CIDomainError("provide callable CI and invariance oracles")
    if type(regime_count) is not int or regime_count < 1:
        raise CIDomainError("regime_count must be a positive integer")
    for name, limit in (("max_queries", max_queries), ("max_pairs", max_pairs)):
        if type(limit) is not int or limit < 0:
            raise CIDomainError(f"{name} must be a nonnegative integer")
    comparison_count = comb(regime_count, 2)
    if comb(len(observed) + comparison_count, 2) > max_pairs:
        raise SearchBudgetExceeded(f"Ψ-FCI exceeded max_pairs={max_pairs}")

    comparison_labels = _comparison_names(set(observed), comparison_count)
    comparison_nodes = dict(zip(comparison_labels, combinations(range(regime_count), 2), strict=True))
    augmented = (*observed, *comparison_labels)
    edges = []
    separators: dict[frozenset[str], tuple[str, ...]] = {}
    queries = 0

    for left, right in combinations(augmented, 2):
        pair = frozenset((left, right))
        if left in comparison_nodes:
            # With comparison vertices appended last, both endpoints are roots.
            separators[pair] = ()
            continue
        regimes = comparison_nodes.get(right)
        pool = tuple(vertex for vertex in observed if vertex not in pair)
        candidates = chain.from_iterable(combinations(pool, size) for size in range(len(pool) + 1))
        for given in candidates:
            if queries == max_queries:
                raise SearchBudgetExceeded(f"Ψ-FCI exceeded max_queries={max_queries}")
            queries += 1
            if regimes is None:
                answer = ci_oracle(CIStatement(left, right, given))
            else:
                answer = invariance_oracle(*regimes, left, given)
            if type(answer) is not bool:
                raise CIDomainError("the CI and invariance oracles must return bool")
            if answer:
                comparison_given = tuple(vertex for vertex in comparison_labels if vertex != right)
                separators[pair] = (*given, *comparison_given)
                break
        else:
            edges.append((left, Mark.CIRCLE, right, Mark.CIRCLE))

    skeleton = EndpointMarkedGraph(nodes=augmented, edges=edges)
    state = _PAGState.from_topology(
        skeleton, separators={pair: frozenset(given) for pair, given in separators.items()},
    )
    try:
        state.apply(0, _r0(state))
        collider_graph = state.topology()
        roots_outward: list[tuple[str, str, Mark]] = []
        for root in comparison_labels:
            for neighbor in state.ordered_neighbors(root):
                roots_outward.extend(((root, neighbor, Mark.TAIL), (neighbor, root, Mark.ARROW)))
        state.apply("+", roots_outward)
        graph = _saturate(state, _CAUSAL_RULES)
    except _OrientationConflict as error:
        raise PAGDomainError(str(error)) from error
    return PsiFCIResult(skeleton, collider_graph, graph, comparison_nodes, separators, queries)
