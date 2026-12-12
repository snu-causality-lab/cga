"""Minimum-cost regime collections for identifying a district product."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import TypeAlias

from ._validation import node_positions, normalize_seeds
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG
from .errors import GraphValidationError
from .experimental_design import _hedge_hull, _intervention_weights
from .generalized_identification import IdentifiedGeneralizedEffect, identify_generalized_causal_effect
from .separator_search import SearchBudgetExceeded
from .subgraph import induced_subgraph


_Regime: TypeAlias = tuple[int, ...]
_Plan: TypeAlias = tuple[Fraction, int, tuple[_Regime, ...]]


@dataclass(frozen=True, slots=True)
class MinimumCostEffectDesign:
    """Hard-intervention target sets, aggregate cost and a gID expression."""

    targets: tuple[tuple[str, ...], ...]
    total_cost: Fraction
    identification: IdentifiedGeneralizedEffect


def find_minimum_cost_effect_design(
    graph: AcyclicDirectedBidirectedGraph | DAG,
    target: str | Iterable[str],
    *,
    costs: Mapping[str, int | Fraction] | None = None,
    allowed: str | Iterable[str] | None = None,
    max_states: int = 100_000,
) -> MinimumCostEffectDesign | None:
    """Minimize the cost of identifying Q[S] under the supplied hard regimes.

    Uses the district partition of Akbari–Etesami–Kiyavash (2025), §4,
    Algorithm 3 and Proposition 3. Each block of districts uses one regime
    that hits all its hedges and leaves the block untouched. Distinct blocks
    may manipulate each other's vertices. Costs are additive, nonnegative,
    and one by default. The full observational joint is available at no cost.

    ``target`` is S in Q[S], the law of S under intervention on its complement.
    The returned gID formula uses complete hard-intervention kernels and a strictly positive full
    observational law. ``None`` means no design using the eligible vertices.
    The work limit counts partition options and hedge-search states.
    """
    if not isinstance(graph, (AcyclicDirectedBidirectedGraph, DAG)):
        raise GraphValidationError("effect design requires a DAG or acyclic directed-bidirected graph")
    if type(max_states) is not int or max_states < 0:
        raise GraphValidationError("max_states must be a nonnegative integer")
    topology = graph.topology
    nodes = topology.nodes
    positions = node_positions(nodes)
    universe = frozenset(nodes)
    subset = normalize_seeds(positions, target)
    if not subset:
        raise GraphValidationError("effect design requires a nonempty target")
    eligible = universe if allowed is None else normalize_seeds(positions, allowed)
    weights = _intervention_weights(nodes, costs)
    districts = tuple(
        district for district in induced_subgraph(topology, subset).districts()
        if _hedge_hull(topology, district, universe) != district
    )
    used_states = 0

    def charge() -> None:
        nonlocal used_states
        used_states += 1
        if used_states > max_states:
            raise SearchBudgetExceeded("effect design exceeds max_states")

    @cache
    def cheapest_regime(block_mask: int) -> _Regime | None:
        block = tuple(d for i, d in enumerate(districts) if block_mask & (1 << i))
        intervenable = eligible.difference(*block)
        pending: list[tuple[frozenset[str], Fraction]] = [(frozenset(), Fraction())]
        seen: set[frozenset[str]] = set()
        best: tuple[Fraction, int, _Regime] | None = None
        while pending:
            chosen, cost = pending.pop()
            if chosen in seen or (best is not None and (cost, len(chosen)) > best[:2]):
                continue
            seen.add(chosen)
            charge()
            retained = universe - chosen
            for district in block:
                hedge = _hedge_hull(topology, district, retained) - district
                if hedge:
                    pending.extend(
                        (chosen | {vertex}, cost + weights[vertex])
                        for vertex in reversed(nodes) if vertex in hedge and vertex in intervenable
                    )
                    break
            else:
                regime = tuple(positions[vertex] for vertex in nodes if vertex in chosen)
                key = (cost, len(regime), regime)
                if best is None or key < best:
                    best = key
        return None if best is None else best[2]

    plans: dict[int, _Plan] = {0: (Fraction(), 0, ())}
    full_mask = (1 << len(districts)) - 1
    for mask in range(1, full_mask + 1):
        first_bit = mask & -mask
        remaining = mask ^ first_bit
        tail = remaining
        while True:
            charge()
            block_mask = first_bit | tail
            other = plans.get(mask ^ block_mask)
            if other is not None:
                regime = cheapest_regime(block_mask)
                if regime is not None:
                    interventions = other[2]
                    if regime and regime not in interventions:
                        interventions = tuple(sorted((*interventions, regime)))
                    total = sum((weights[nodes[i]] for row in interventions for i in row), Fraction())
                    candidate = (total, len(interventions), interventions)
                    if mask not in plans or candidate < plans[mask]:
                        plans[mask] = candidate
            if not tail:
                break
            tail = (tail - 1) & remaining

    plan = plans.get(full_mask)
    if plan is None:
        return None
    regimes = tuple(tuple(nodes[i] for i in row) for row in plan[2])
    identification = identify_generalized_causal_effect(
        graph, outcomes=subset, interventions=universe - subset, experiment_interventions=((), *regimes),
    )
    if not isinstance(identification, IdentifiedGeneralizedEffect):
        raise RuntimeError("minimum-cost district design disagrees with gID")
    return MinimumCostEffectDesign(regimes, plan[0], identification)
