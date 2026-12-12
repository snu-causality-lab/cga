"""Finite assignment-cover and approximate skeleton-separation designs."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from typing import TypeAlias

from ._validation import node_positions, normalize_nodes, require_vertex
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .experimental_design import _intervention_weights
from .separator_search import SearchBudgetExceeded


_Assignment: TypeAlias = tuple[tuple[str, str], ...]
_CoverGraph: TypeAlias = AcyclicDirectedBidirectedGraph | DAG


@dataclass(frozen=True, slots=True)
class InterventionAssignmentRequirement:
    """Vertices to leave untouched and prescribed values of their outside parents."""

    untouched: tuple[str, ...]
    parent_values: _Assignment


def _coverage_requirements(
    graph: _CoverGraph, alphabet: tuple[str, ...], max_requirements: int,
) -> Iterator[InterventionAssignmentRequirement]:
    if not isinstance(graph, (AcyclicDirectedBidirectedGraph, DAG)):
        raise GraphValidationError("assignment coverage requires an acyclic directed-bidirected graph")
    if type(max_requirements) is not int or max_requirements < 1:
        raise GraphValidationError("max_requirements must be a positive integer")

    topology = graph.topology
    count = 0
    for district in topology.districts():
        members = tuple(node for node in topology.nodes if node in district)
        for size in range(1, len(members) + 1):
            for untouched in combinations(members, size):
                parents = topology.external_directed_parents(untouched)
                ordered = tuple(node for node in topology.nodes if node in parents)
                count += len(alphabet) ** len(ordered)
                if count > max_requirements:
                    raise SearchBudgetExceeded(f"assignment coverage exceeds max_requirements={max_requirements}")
                for values in product(alphabet, repeat=len(ordered)):
                    yield InterventionAssignmentRequirement(untouched, tuple(zip(ordered, values, strict=True)))


def _alphabet(values: Iterable[str]) -> tuple[str, ...]:
    alphabet = normalize_nodes(values)
    if not alphabet:
        raise GraphValidationError("the intervention alphabet must be nonempty")
    return alphabet


def _assignment_map(
    row: Iterable[tuple[str, str]], positions: dict[str, int], alphabet: tuple[str, ...],
) -> dict[str, str]:
    try:
        pairs = tuple(row)
    except TypeError as error:
        raise GraphValidationError("each intervention must give vertex–value pairs") from error
    assignment: dict[str, str] = {}
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise GraphValidationError("each intervention must give vertex–value pairs")
        vertex = require_vertex(positions, pair[0])
        value = pair[1]
        if vertex in assignment or value not in alphabet:
            raise GraphValidationError("each intervention vertex needs one value in the alphabet")
        assignment[vertex] = value
    return assignment


def uncovered_intervention_assignments(
    graph: _CoverGraph, interventions: Iterable[Iterable[tuple[str, str]]], *,
    alphabet: Iterable[str], max_requirements: int = 100_000,
) -> tuple[InterventionAssignmentRequirement, ...]:
    """Return missing covering rows in Acharya et al. (2018), Definition 1."""
    if not isinstance(graph, (AcyclicDirectedBidirectedGraph, DAG)):
        raise GraphValidationError("assignment coverage requires an acyclic directed-bidirected graph")
    values = _alphabet(alphabet)
    positions = node_positions(graph.topology.nodes)
    rows = tuple(_assignment_map(row, positions, values) for row in interventions)
    return tuple(
        requirement for requirement in _coverage_requirements(graph, values, max_requirements)
        if not any(
            all(node not in row for node in requirement.untouched)
            and all(row.get(node) == value for node, value in requirement.parent_values)
            for row in rows
        )
    )


def assignment_covering_intervention_design(
    graph: _CoverGraph, *, alphabet: Iterable[str], max_requirements: int = 100_000,
) -> tuple[_Assignment, ...]:
    """Construct one exact covering design using each distinct parent assignment.

    Each row leaves its corresponding district subset untouched. The design
    exhaustively enumerates the finite requirements of Acharya et al. (2018).
    """
    return tuple(dict.fromkeys(
        requirement.parent_values
        for requirement in _coverage_requirements(graph, _alphabet(alphabet), max_requirements)
    ))


@dataclass(frozen=True, slots=True)
class ApproximateSeparatingDesign:
    targets: tuple[tuple[str, ...], ...]
    unseparated_edges: tuple[tuple[str, str], ...]
    total_cost: Fraction


def find_minimum_cost_approximate_separating_design(
    skeleton: EndpointMarkedGraph, *, experiments: int, epsilon: Fraction,
    costs: Mapping[str, int | Fraction] | None = None, max_states: int = 100_000,
) -> ApproximateSeparatingDesign | None:
    """Exactly solve Addanki et al.'s finite epsilon-separation objective.

    The design uses at most ``experiments`` binary columns and leaves strictly
    fewer than ``epsilon * n**2`` undirected edges unseparated. A bounded
    exhaustive search minimizes the sum of manipulated vertex costs.
    """
    if not isinstance(skeleton, EndpointMarkedGraph) or any(
        left_mark is not Mark.TAIL or right_mark is not Mark.TAIL
        for _, left_mark, _, right_mark in skeleton.edges
    ):
        raise GraphValidationError("approximate separating designs require an undirected skeleton")
    if type(experiments) is not int or experiments < 0:
        raise GraphValidationError("experiments must be a nonnegative integer")
    if not isinstance(epsilon, Fraction) or not 0 < epsilon <= 1:
        raise GraphValidationError("epsilon must be an exact Fraction in (0, 1]")
    if type(max_states) is not int or max_states < 1:
        raise GraphValidationError("max_states must be a positive integer")

    nodes = skeleton.nodes
    n = len(nodes)
    weights = _intervention_weights(nodes, costs)
    positions = node_positions(nodes)
    edges = tuple(sorted(
        ((a, b) for a, _, b, _ in skeleton.edges),
        key=lambda edge: (positions[edge[0]], positions[edge[1]]),
    ))
    if not nodes:
        return None
    if not edges:
        return ApproximateSeparatingDesign((), (), Fraction())
    if n * experiments >= max_states.bit_length():
        raise SearchBudgetExceeded(f"separating design exceeds max_states={max_states}")
    limit = epsilon * n**2
    indexed = tuple((positions[a], positions[b]) for a, b in edges)
    ordered_costs = tuple(weights[node] for node in nodes)
    best: tuple[Fraction, tuple[int, ...], tuple[tuple[str, str], ...]] | None = None
    for columns in product(range(1 << experiments), repeat=n):
        unseparated = tuple(
            edge for edge, (i, j) in zip(edges, indexed, strict=True) if columns[i] == columns[j]
        )
        if len(unseparated) >= limit:
            continue
        cost = sum((weight * signature.bit_count() for weight, signature in zip(ordered_costs, columns, strict=True)), Fraction())
        if best is None or (cost, columns) < best[:2]:
            best = cost, columns, unseparated
    if best is None:
        return None
    cost, columns, unseparated = best
    targets = tuple(
        tuple(node for node, signature in zip(nodes, columns, strict=True) if signature & (1 << i))
        for i in range(experiments)
    )
    return ApproximateSeparatingDesign(tuple(row for row in targets if row), unseparated, cost)
