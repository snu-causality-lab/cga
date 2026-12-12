"""Symbolic graph-surgery predictors under observed-mechanism changes."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations

from ._validation import node_positions, normalize_seeds, require_vertex
from .conditional_identification import (
    IdentifiedConditionalEffect,
    identify_conditional_causal_effect,
)
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .errors import GraphValidationError
from .identification import IdentifiedEffect, identify_causal_effect
from .probability import ProbabilityExpression, Ratio, Summation
from .separator_search import SearchBudgetExceeded


@dataclass(frozen=True, slots=True)
class GraphSurgeryCandidate:
    """A prediction query and the normalized formula identified from observation."""

    interventions: tuple[str, ...]
    conditioned_on: tuple[str, ...]
    kernel_outcomes: tuple[str, ...]
    formula: ProbabilityExpression


def graph_surgery_candidates(
    graph: AcyclicDirectedBidirectedGraph | DAG,
    *,
    target: str,
    mutable: str | Iterable[str] = (),
    max_conditioning_sets: int = 100_000,
) -> tuple[GraphSurgeryCandidate, ...]:
    """Enumerate symbolic candidates in Subbaswamy et al. (2019), Algorithm 2.

    Supply the observed ADMG without the selection roots and the observed
    variables whose mechanisms can change. Each candidate uses the source
    observational law. A normalized likelihood may use ``target`` as an
    intervention in its underlying causal query. Predictors can be compared
    using an application-specific validation loss.
    """
    if not isinstance(graph, (AcyclicDirectedBidirectedGraph, DAG)):
        raise GraphValidationError("graph surgery requires a validated DAG or ADMG")
    if type(max_conditioning_sets) is not int or max_conditioning_sets < 0:
        raise GraphValidationError("max_conditioning_sets must be a nonnegative integer")
    topology = graph.topology
    nodes = topology.nodes
    positions = node_positions(nodes)
    require_vertex(positions, target)
    mutable_set = normalize_seeds(positions, mutable)
    eligible = tuple(node for node in nodes if node not in mutable_set and node != target)
    if 1 << len(eligible) > max_conditioning_sets:
        raise SearchBudgetExceeded("graph-surgery enumeration exceeds max_conditioning_sets")

    target_children = topology.directed_children(target)
    target_mutilated = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=nodes,
        directed=((a, b) for a, b in topology.directed if b != target),
        bidirected=((a, b) for a, b in topology.bidirected if target not in (a, b)),
    ))
    base = mutable_set - {target}
    candidates = []
    for size in range(len(eligible) + 1):
        for conditioned_on in combinations(eligible, size):
            if target not in mutable_set:
                direct = identify_conditional_causal_effect(
                    graph, outcomes=target, interventions=base, conditioned_on=conditioned_on,
                )
                if isinstance(direct, IdentifiedConditionalEffect):
                    moved = set(direct.rule_two_interventions)
                    candidates.append(GraphSurgeryCandidate(
                        tuple(node for node in nodes if node in base or node in moved),
                        conditioned_on,
                        tuple(node for node in nodes if node == target or (node in conditioned_on and node not in moved)),
                        direct.formula,
                    ))

            if not target_children.intersection(conditioned_on):
                continue
            reduced = identify_conditional_causal_effect(
                target_mutilated, outcomes=target, interventions=base, conditioned_on=conditioned_on,
            )
            moved = set(reduced.rule_two_interventions)
            outcomes = tuple(node for node in conditioned_on if node not in moved)
            if not target_children.intersection(outcomes):
                continue
            interventions = tuple(node for node in nodes if node == target or node in base or node in moved)
            causal = identify_causal_effect(graph, outcomes=outcomes, interventions=interventions)
            if isinstance(causal, IdentifiedEffect):
                formula = Ratio(causal.formula, Summation(target, causal.formula))
                candidates.append(GraphSurgeryCandidate(interventions, conditioned_on, outcomes, formula))
    return tuple(candidates)
