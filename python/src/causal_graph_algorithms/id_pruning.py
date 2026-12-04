"""Optional observational ID pruning for Tikka and Karvanen's Corollary 11."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from ._immutable import _ImmutableValue
from ._validation import node_positions, normalize_seeds
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG
from .errors import IdentificationDomainError
from .identification import (
    _DOMAIN_MESSAGE,
    _FACTORY_TOKEN,
    _OVERLAP_MESSAGE,
    IdentifiedEffect,
    IdentificationResult,
    identify_causal_effect,
)
from .projection import latent_projection
from .subgraph import induced_subgraph


@dataclass(frozen=True, slots=True)
class IDPruningPlan(_ImmutableValue):
    """Original query, Corollary 11 test, and the graph selected for ID."""

    graph: DAG | AcyclicDirectedBidirectedGraph
    outcomes: tuple[str, ...]
    interventions: tuple[str, ...]
    ancestral_vertices: tuple[str, ...]
    candidates: tuple[str, ...]
    added_directed: tuple[tuple[str, str], ...]
    added_bidirected: tuple[tuple[str, str], ...]
    reduced_graph: DAG | AcyclicDirectedBidirectedGraph
    reduced_interventions: tuple[str, ...]

    @property
    def applied(self) -> bool:
        return bool(self.candidates) and not (self.added_directed or self.added_bidirected)


def id_pruning_plan(
    graph: DAG | AcyclicDirectedBidirectedGraph,
    *,
    outcomes: str | Iterable[str],
    interventions: str | Iterable[str] = (),
) -> IDPruningPlan:
    """Check whether outcome-disconnected ancestors can be pruned together."""
    if not isinstance(graph, (DAG, AcyclicDirectedBidirectedGraph)):
        raise IdentificationDomainError(_DOMAIN_MESSAGE)
    topology = graph.topology
    positions = node_positions(topology.nodes)
    y = normalize_seeds(positions, outcomes)
    x = normalize_seeds(positions, interventions)
    if y & x:
        raise IdentificationDomainError(_OVERLAP_MESSAGE)
    ordered_y = tuple(node for node in topology.nodes if node in y)
    ordered_x = tuple(node for node in topology.nodes if node in x)

    ancestors = topology.directed_ancestors_reflexive(y)
    ancestral = induced_subgraph(graph, ancestors)
    ancestral_topology = ancestral.topology
    adjacent: dict[str, set[str]] = {node: set() for node in ancestral_topology.nodes}
    for source, target in ancestral_topology.directed:
        if target not in x:
            adjacent[source].add(target)
            adjacent[target].add(source)
    for left, right in ancestral_topology.bidirected:
        if left not in x and right not in x:
            adjacent[left].add(right)
            adjacent[right].add(left)
    reached = set(y)
    queue = deque(ordered_y)
    while queue:
        for node in adjacent[queue.popleft()] - reached:
            reached.add(node)
            queue.append(node)
    candidates = tuple(node for node in ancestral_topology.nodes if node not in reached)
    if not candidates:
        return IDPruningPlan(
            graph, ordered_y, ordered_x, ancestral_topology.nodes,
            (), (), (), graph, ordered_x,
        )

    reduced = induced_subgraph(ancestral, reached)
    projection = latent_projection(ancestral, reached).topology
    added_directed = tuple(sorted(
        projection.directed - reduced.topology.directed,
        key=lambda edge: (positions[edge[0]], positions[edge[1]]),
    ))
    added_bidirected = tuple(sorted(
        projection.bidirected - reduced.topology.bidirected,
        key=lambda edge: (positions[edge[0]], positions[edge[1]]),
    ))
    if added_directed or added_bidirected:
        reduced = graph
    return IDPruningPlan(
        graph, ordered_y, ordered_x, ancestral_topology.nodes, candidates,
        added_directed, added_bidirected, reduced,
        tuple(node for node in ordered_x if node in reduced.topology.nodes),
    )


def identify_causal_effect_with_pruning(
    graph: DAG | AcyclicDirectedBidirectedGraph,
    *,
    outcomes: str | Iterable[str],
    interventions: str | Iterable[str] = (),
) -> IdentificationResult:
    """Run observational ID with an optional Corollary 11 graph reduction.

    Successful formulas retain the metadata of the input query. On failure
    after reduction, rerun on the input graph to obtain its exact-query hedge.
    """
    plan = id_pruning_plan(graph, outcomes=outcomes, interventions=interventions)
    result = identify_causal_effect(
        plan.reduced_graph, outcomes=plan.outcomes, interventions=plan.reduced_interventions,
    )
    if not plan.applied:
        return result
    if isinstance(result, IdentifiedEffect):
        return IdentifiedEffect(
            _FACTORY_TOKEN, graph=graph, outcomes=plan.outcomes,
            interventions=plan.interventions, formula=result.formula,
        )
    return identify_causal_effect(
        graph, outcomes=plan.outcomes, interventions=plan.interventions,
    )
