"""Verification of a supplied DAG by perfect or stochastic interventions.

Choo, Shiragur and Bhattacharyya (NeurIPS 2022), Choo and Shiragur
(AISTATS 2023), and Choo, Shiragur and Uhler (AISTATS 2024).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from types import MappingProxyType
from typing import TypeAlias

from ._validation import node_positions, normalize_pair, normalize_seeds
from .ancestral import _directed_edges
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .experimental_design import _intervention_weights, find_minimum_cost_skeleton_design
from .identification import _topological_order
from .interventional_essential_graph import dag_interventional_essential_graph
from .separator_search import SearchBudgetExceeded


_Arrow: TypeAlias = tuple[str, str]
_Targets: TypeAlias = Iterable[str | Iterable[str]]
_ActionLaws: TypeAlias = Mapping[str, Iterable[tuple[str | Iterable[str], int | Fraction]]]
_Plan: TypeAlias = tuple[Fraction, int, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class AtomicVerificationDesign:
    """Separate singleton interventions in the DAG's declared vertex order."""

    targets: tuple[str, ...]
    total_cost: Fraction


def covered_edges(graph: DAG) -> tuple[_Arrow, ...]:
    """Return arrows a → b with Pa(b) = Pa(a) ∪ {a} in graph order."""
    if not isinstance(graph, DAG):
        raise GraphValidationError("intervention verification requires a validated DAG")
    raw = graph.topology
    parents: dict[str, set[str]] = {vertex: set() for vertex in raw.nodes}
    for a, b in raw.directed:
        parents[b].add(a)
    positions = node_positions(raw.nodes)
    matches = ((a, b) for a, b in raw.directed if parents[b] == parents[a] | {a})
    return tuple(sorted(
        matches, key=lambda arrow: (positions[arrow[0]], positions[arrow[1]]),
    ))


def _regimes(graph: DAG, prior_targets: _Targets) -> tuple[frozenset[str], ...]:
    if not isinstance(graph, DAG):
        raise GraphValidationError("intervention verification requires a validated DAG")
    if isinstance(prior_targets, (str, bytes)):
        raise GraphValidationError("supply a collection of prior intervention target sets")
    positions = node_positions(graph.topology.nodes)
    try:
        return (frozenset(), *(normalize_seeds(positions, row) for row in prior_targets))
    except TypeError as error:
        raise GraphValidationError("prior intervention target sets must be iterable") from error


def _cuts(edge: _Arrow, targets: frozenset[str]) -> bool:
    a, b = edge
    return (a in targets) != (b in targets)


def _unresolved_covered_edges(
    graph: DAG, regimes: tuple[frozenset[str], ...],
) -> tuple[_Arrow, ...]:
    return tuple(
        edge for edge in covered_edges(graph)
        if not any(_cuts(edge, targets) for targets in regimes)
    )


def _minimum_cover_plan(
    nodes: tuple[str, ...],
    edges: Iterable[_Arrow],
    costs: Mapping[str, int | Fraction] | None,
) -> AtomicVerificationDesign:
    forest = EndpointMarkedGraph(
        nodes=nodes, edges=((a, Mark.TAIL, b, Mark.TAIL) for a, b in edges),
    )
    design = find_minimum_cost_skeleton_design(forest, costs=costs)
    chosen = set(chain.from_iterable(design.targets))
    return AtomicVerificationDesign(
        tuple(vertex for vertex in nodes if vertex in chosen), design.total_cost,
    )


def _merge_plans(parts: Iterable[_Plan]) -> _Plan:
    plans = tuple(parts)
    return (
        sum((part[0] for part in plans), Fraction()),
        sum(part[1] for part in plans),
        tuple(sorted(chain.from_iterable(part[2] for part in plans))),
    )


def _minimum_interval_stabbing(
    graph: DAG, required_edges: set[_Arrow], weights: Mapping[str, Fraction],
) -> _Plan:
    raw = graph.topology
    order = _topological_order(raw)
    order_rank = node_positions(order)
    positions = node_positions(raw.nodes)
    # The residual DAG is moral. Each vertex's latest parent is its parent
    # in the Hasse forest because all other parents precede it along edges.
    parents = {vertex: raw.directed_parents(vertex) for vertex in order}
    roots = []
    children: dict[str, list[str]] = {vertex: [] for vertex in order}
    paths: dict[str, tuple[str, ...]] = {}
    for vertex in order:
        if parents[vertex]:
            parent = max(parents[vertex], key=order_rank.__getitem__)
            paths[vertex] = (*paths[parent], vertex)
            children[parent].append(vertex)
        else:
            paths[vertex] = (vertex,)
            roots.append(vertex)

    eligible: dict[_Arrow, set[str]] = {edge: set() for edge in required_edges}
    for vertex in order:
        experiment = dag_interventional_essential_graph(graph, [(), (vertex,)])
        for edge in required_edges.intersection(_directed_edges(experiment.topology)):
            eligible[edge].add(vertex)

    cutoff = dict.fromkeys(order, -1)
    for (_, bottom), vertices in eligible.items():
        path = paths[bottom]
        first = len(path) - len(vertices)
        # Theorem 10: singleton interventions that orient an arc form an
        # interval ending at its head in the residual graph's Hasse forest.
        if not vertices or vertices != set(path[first:]):
            raise RuntimeError("singleton intervention outcomes are not a Hasse interval")
        cutoff[bottom] = max(cutoff[bottom], first)

    plans: dict[str, tuple[_Plan, ...]] = {}
    for vertex in reversed(order):
        depth = len(paths[vertex]) - 1
        child_plans = [plans[child] for child in children[vertex]]
        selected = _merge_plans([
            (weights[vertex], 1, (positions[vertex],)),
            *(row[depth + 1] for row in child_plans),
        ])
        # At an interval endpoint, its deepest selected ancestor hits every
        # ending interval iff it reaches the largest of their start depths.
        plans[vertex] = tuple(
            min(selected, _merge_plans(row[previous + 1] for row in child_plans))
            if previous >= cutoff[vertex] else selected
            for previous in range(-1, depth)
        )
    return _merge_plans(plans[vertex][0] for vertex in roots)


def find_minimum_atomic_verifying_set(
    graph: DAG,
    *,
    target_edges: Iterable[_Arrow] | None = None,
    costs: Mapping[str, int | Fraction] | None = None,
    prior_targets: _Targets = (),
) -> AtomicVerificationDesign:
    """Find a minimum additive-cost plan for verifying a supplied DAG.

    Observation is available. Each entry in `prior_targets` is an already
    observed perfect intervention on the supplied DAG. Costs are exact
    nonnegative integers or rationals and default to one per vertex.

    With `target_edges=None`, the plan verifies all arrows using a minimum
    vertex cover of the unresolved covered-edge forest (NeurIPS 2022,
    Theorems 9 and 13). For an explicit subset of directed arrows in the
    supplied DAG, solve weighted interval stabbing on the residual Hasse
    forest (AISTATS 2023, Theorems 7, 10 and 15). An empty result means
    the requested arrows were already oriented.
    """
    regimes = _regimes(graph, prior_targets)
    raw = graph.topology
    if target_edges is None:
        return _minimum_cover_plan(raw.nodes, _unresolved_covered_edges(graph, regimes), costs)

    positions = node_positions(raw.nodes)
    weights = _intervention_weights(raw.nodes, costs)
    try:
        requested = {normalize_pair(edge, positions, relation="target edge") for edge in target_edges}
    except TypeError as error:
        raise GraphValidationError("supply a collection of target edges") from error
    arrows = set(raw.directed)
    if not requested <= arrows:
        raise GraphValidationError("every target edge must be a directed arrow in the supplied DAG")

    current = dag_interventional_essential_graph(graph, regimes)
    known = set(_directed_edges(current.topology))
    remaining = requested - known
    if not remaining:
        return AtomicVerificationDesign((), Fraction())
    residual = DAG.from_graph(DirectedBidirectedGraph(
        nodes=raw.nodes, directed=(edge for edge in raw.directed if edge not in known),
    ))
    total, _, selected = _minimum_interval_stabbing(residual, remaining, weights)
    return AtomicVerificationDesign(tuple(raw.nodes[index] for index in selected), total)


@dataclass(frozen=True, slots=True)
class OffTargetOutcome:
    targets: tuple[str, ...]
    probability: Fraction
    cut_edges: tuple[_Arrow, ...]


@dataclass(frozen=True, slots=True)
class OffTargetActionCoverage:
    name: str
    outcomes: tuple[OffTargetOutcome, ...]
    edge_probabilities: tuple[Fraction, ...]


@dataclass(frozen=True, slots=True)
class OffTargetVerificationCoverage:
    """Stochastic set-cover instance with marginals aligned to required edges."""

    required_edges: tuple[_Arrow, ...]
    actions: tuple[OffTargetActionCoverage, ...]


def off_target_verification_coverage(
    graph: DAG,
    action_outcomes: _ActionLaws,
    *,
    prior_targets: _Targets = (),
) -> OffTargetVerificationCoverage:
    """Reduce known-DAG off-target verification to stochastic set cover.

    An action maps to pairs of realized targets and exact probabilities.
    The probabilities for each action sum to one. Each realized target
    cuts an edge iff it contains exactly one endpoint (AISTATS 2024,
    Definition 8 and Lemma 9). Marginals preserve the declared edge order
    and each outcome retains its joint set of edges cut.
    """
    regimes = _regimes(graph, prior_targets)
    required = _unresolved_covered_edges(graph, regimes)
    positions = node_positions(graph.topology.nodes)
    if not isinstance(action_outcomes, Mapping):
        raise GraphValidationError("off-target outcomes must be supplied by named action")
    actions = []
    for name, support in action_outcomes.items():
        if not isinstance(name, str) or not name:
            raise GraphValidationError("action names must be nonempty strings")
        outcomes = []
        masses = dict.fromkeys(required, Fraction())
        total = Fraction()
        try:
            rows = iter(support)
        except TypeError as error:
            raise GraphValidationError("off-target action laws must be iterable") from error
        for row in rows:
            try:
                target, probability = row
            except (TypeError, ValueError) as error:
                raise GraphValidationError("supply off-target pairs of realized targets and probability") from error
            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, Fraction))
                or not 0 <= probability <= 1
            ):
                raise GraphValidationError("off-target probabilities must be exact rationals in [0, 1]")
            targets = normalize_seeds(positions, target)
            cut = tuple(edge for edge in required if _cuts(edge, targets))
            mass = Fraction(probability)
            outcomes.append(OffTargetOutcome(
                tuple(vertex for vertex in positions if vertex in targets), mass, cut,
            ))
            total += mass
            for edge in cut:
                masses[edge] += mass
        if total != 1:
            raise GraphValidationError(f"off-target probabilities for {name!r} must sum to one")
        actions.append(OffTargetActionCoverage(name, tuple(outcomes), tuple(masses.values())))
    return OffTargetVerificationCoverage(required, tuple(actions))


@dataclass(frozen=True, slots=True)
class OffTargetVerificationPolicy:
    """Best action for every nonempty set of still-unverified covered edges."""

    expected_cost: Fraction
    actions: Mapping[frozenset[_Arrow], str]


def find_optimal_off_target_verifying_policy(
    graph: DAG,
    action_outcomes: _ActionLaws,
    *,
    costs: Mapping[str, int | Fraction] | None = None,
    prior_targets: _Targets = (),
    max_states: int = 4096,
) -> OffTargetVerificationPolicy | None:
    """Solve the small stochastic cover from the 2024 reduction exactly.

    Each attempt uses a fresh independent draw from its chosen action law.
    Use the observed realized targets to remove their cut edges before
    choosing the next action. Costs are nonnegative rationals (default one).
    None means some required edge has zero chance of being cut by any action.

    The exact Bellman calculation uses up to 2^m states for m unresolved
    covered edges and raises SearchBudgetExceeded past `max_states`.
    The AISTATS 2024 approximation uses an LP with marginal probabilities;
    this reference policy uses full joint outcomes.
    """
    if isinstance(max_states, bool) or not isinstance(max_states, int) or max_states < 1:
        raise GraphValidationError("max_states must be a positive integer")
    coverage = off_target_verification_coverage(graph, action_outcomes, prior_targets=prior_targets)
    weights = _intervention_weights(tuple(action.name for action in coverage.actions), costs)
    edges = coverage.required_edges
    if any(not any(action.edge_probabilities[i] for action in coverage.actions) for i in range(len(edges))):
        return None
    state_count = 1 << len(edges)
    if state_count > max_states:
        raise SearchBudgetExceeded("off-target verification exhausted max_states")

    bits = {edge: 1 << i for i, edge in enumerate(edges)}
    transitions = [
        (action.name, tuple((sum(bits[edge] for edge in row.cut_edges), row.probability)
                            for row in action.outcomes if row.probability and row.cut_edges))
        for action in coverage.actions
    ]
    values = [Fraction()]
    actions: dict[frozenset[_Arrow], str] = {}
    for remaining in range(1, state_count):
        candidates = []
        for action_name, outcomes in transitions:
            progress = [(remaining & ~cut, mass) for cut, mass in outcomes if remaining & cut]
            progress_mass = sum((mass for _, mass in progress), Fraction())
            if progress_mass:
                future_cost = sum((values[next_state] * mass for next_state, mass in progress), Fraction())
                # Isolate stationary retry probability on the left of the
                # Bellman equation. A productive transition uses a smaller mask.
                candidates.append(((weights[action_name] + future_cost) / progress_mass, action_name))
        value, best = min(candidates)
        values.append(value)
        actions[frozenset(edge for edge, bit in bits.items() if remaining & bit)] = best
    return OffTargetVerificationPolicy(values[-1], MappingProxyType(actions))
