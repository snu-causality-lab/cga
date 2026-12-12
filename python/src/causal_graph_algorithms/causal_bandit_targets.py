"""Graphical intervention targets for structural causal bandits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import TypeAlias

from ._validation import node_positions, normalize_seeds, require_vertex
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .errors import GraphValidationError
from .projection import latent_projection
from .separator_search import SearchBudgetExceeded
from .subgraph import induced_subgraph


_BanditGraph: TypeAlias = AcyclicDirectedBidirectedGraph | DAG


@dataclass(frozen=True, slots=True)
class InterventionalBorder:
    """Minimum UC-territory and its outside parents, in vertex order."""

    territory: tuple[str, ...]
    border: tuple[str, ...]


def _bandit_topology(graph: _BanditGraph) -> DirectedBidirectedGraph:
    if not isinstance(graph, (AcyclicDirectedBidirectedGraph, DAG)):
        raise GraphValidationError("causal bandit targets require a DAG or acyclic directed-bidirected graph")
    return graph.topology


def _cut_incoming(topology: DirectedBidirectedGraph, chosen: frozenset[str]) -> DirectedBidirectedGraph:
    if not chosen:
        return topology
    return DirectedBidirectedGraph(
        nodes=topology.nodes,
        directed=((a, b) for a, b in topology.directed if b not in chosen),
        bidirected=((a, b) for a, b in topology.bidirected if a not in chosen and b not in chosen),
    )


def _border(topology: DirectedBidirectedGraph, outcome: str) -> InterventionalBorder:
    ancestral = induced_subgraph(topology, topology.directed_ancestors_reflexive(outcome))
    territory = frozenset((outcome,))
    while True:
        districts = frozenset().union(*(ancestral.district(vertex) for vertex in territory))
        expanded = ancestral.directed_descendants_reflexive(districts)
        if expanded == territory:
            break
        territory = expanded
    parents = topology.external_directed_parents(territory)
    return InterventionalBorder(
        tuple(vertex for vertex in topology.nodes if vertex in territory),
        tuple(vertex for vertex in topology.nodes if vertex in parents),
    )


def interventional_border(
    graph: _BanditGraph, outcome: str, *, intervened: str | Iterable[str] = (),
) -> InterventionalBorder:
    """Return Lee–Bareinboim (2018), Definitions 3–4, on the mutilated graph.

    A perfect intervention removes incoming directed and incident bidirected
    edges. The closure alternates districts and descendants in the outcome's
    ancestral subgraph.
    """
    topology = _bandit_topology(graph)
    positions = node_positions(topology.nodes)
    require_vertex(positions, outcome)
    chosen = normalize_seeds(positions, intervened)
    if outcome in chosen:
        raise GraphValidationError("the reward cannot be an intervention target")
    return _border(_cut_incoming(topology, chosen), outcome)


def possibly_optimal_intervention_sets(
    graph: _BanditGraph,
    outcome: str,
    *,
    nonmanipulable: str | Iterable[str] = (),
    max_states: int = 100_000,
) -> tuple[tuple[str, ...], ...]:
    """Enumerate graphical POMISs by the interventional-border fixed point.

    Theorem 6 of Lee–Bareinboim (2018) characterizes each answer. If some
    vertices cannot be manipulated, marginalize them first as in
    Lee–Bareinboim (2019), Propositions 2–4. Enumerate only ancestors of the
    reward in either case. Answers are in size and declared vertex order.
    The limit counts candidate subsets and raises before an incomplete result.
    """
    topology = _bandit_topology(graph)
    positions = node_positions(topology.nodes)
    require_vertex(positions, outcome)
    forbidden = normalize_seeds(positions, nonmanipulable)
    if outcome in forbidden:
        raise GraphValidationError("nonmanipulable vertices must exclude the reward")
    if type(max_states) is not int or max_states < 0:
        raise GraphValidationError("max_states must be a nonnegative integer")
    if forbidden:
        topology = latent_projection(graph, (v for v in topology.nodes if v not in forbidden)).topology
    ancestors = topology.directed_ancestors_strict(outcome)
    candidates = tuple(node for node in topology.nodes if node in ancestors)
    if 1 << len(candidates) > max_states:
        raise SearchBudgetExceeded("POMIS enumeration exceeds max_states")
    return tuple(
        chosen for size in range(len(candidates) + 1) for chosen in combinations(candidates, size)
        if _border(_cut_incoming(topology, frozenset(chosen)), outcome).border == chosen
    )
