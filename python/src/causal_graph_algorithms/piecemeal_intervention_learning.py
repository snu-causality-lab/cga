"""Score candidate graphs using hard experiments on overlapping subsets."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, TypeAlias

from ._validation import node_positions, normalize_pair, normalize_seeds
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .errors import GraphValidationError
from .separation import m_separated


_Candidate: TypeAlias = DAG | AcyclicDirectedBidirectedGraph
_EdgeState: TypeAlias = Literal["forward", "backward", "absent"]
_EDGE_STATES: tuple[_EdgeState, ...] = ("forward", "backward", "absent")


def _candidate_graphs(candidates: Iterable[_Candidate]) -> tuple[_Candidate, ...]:
    graphs = tuple(candidates)
    if not graphs or any(not isinstance(graph, (DAG, AcyclicDirectedBidirectedGraph)) for graph in graphs):
        raise GraphValidationError("supply at least one validated DAG or acyclic ADMG")
    vertices = set(graphs[0].topology.nodes)
    if any(set(graph.topology.nodes) != vertices for graph in graphs[1:]):
        raise GraphValidationError("candidate graphs must have the same vertices")
    return graphs


def _intervene(graph: _Candidate, targets: frozenset[str]) -> _Candidate:
    if not targets:
        return graph
    topology = graph.topology
    return AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=topology.nodes,
        directed=((a, b) for a, b in topology.directed if b not in targets),
        bidirected=((a, b) for a, b in topology.bidirected if a not in targets and b not in targets),
    ))


@dataclass(frozen=True, slots=True)
class WeightedInterventionalCI:
    """One measured CI judgment with a nonnegative penalty for its violation."""

    left: str
    right: str
    independent: bool
    given: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    weight: int | Fraction = 1


@dataclass(frozen=True, slots=True)
class MinimumWeightCIViolations:
    """Minimum penalty and zero-based indices of all tied input candidates."""

    cost: Fraction
    candidate_indices: tuple[int, ...]
    violated_constraint_indices: tuple[tuple[int, ...], ...]


def minimum_weight_ci_violations(
    candidates: Iterable[_Candidate], constraints: Iterable[WeightedInterventionalCI],
) -> MinimumWeightCIViolations:
    """Minimize weighted constraint violation over the supplied candidate graphs.

    Hyttinen–Eberhardt–Järvisalo (2014), Eq. (1) and Supplement A/F.
    Variables omitted from a query remain available as intermediate vertices
    in separation. Hard targets lose incoming arrows and bidirected incident
    edges. Each constraint must have a Boolean judgment and an exact
    nonnegative weight.
    """
    graphs = _candidate_graphs(candidates)
    positions = node_positions(graphs[0].topology.nodes)
    cases = []
    for query in constraints:
        if not isinstance(query, WeightedInterventionalCI):
            raise GraphValidationError("supply weighted intervention CI records")
        left, right = normalize_pair((query.left, query.right), positions, relation="CI endpoints")
        given = normalize_seeds(positions, query.given)
        targets = normalize_seeds(positions, query.targets)
        if left in given or right in given:
            raise GraphValidationError("CI endpoints must be outside the conditioning set")
        if type(query.independent) is not bool:
            raise GraphValidationError("CI judgments must be bool values")
        if type(query.weight) not in (int, Fraction) or query.weight < 0:
            raise GraphValidationError("CI penalties must be nonnegative integers or fractions")
        cases.append((left, right, given, targets, query.independent, Fraction(query.weight)))

    best_cost: Fraction | None = None
    minima: list[int] = []
    exclusions: list[tuple[int, ...]] = []
    regimes = {targets for _, _, _, targets, _, _ in cases}
    for index, graph in enumerate(graphs):
        mutilated = {targets: _intervene(graph, targets) for targets in regimes}
        violated = tuple(i for i, (a, b, given, targets, ci, _) in enumerate(cases)
                         if m_separated(mutilated[targets], a, b, given=given) != ci)
        cost = sum((cases[i][-1] for i in violated), Fraction())
        if best_cost is None or cost < best_cost:
            best_cost = cost
            minima.clear()
            exclusions.clear()
        if cost == best_cost:
            minima.append(index)
            exclusions.append(violated)
    assert best_cost is not None
    return MinimumWeightCIViolations(best_cost, tuple(minima), tuple(exclusions))


@dataclass(frozen=True, slots=True)
class PiecemealExperiment:
    """Candidate edge states and pairwise experimental outcome classes."""

    possible_edge_states: tuple[_EdgeState, ...]
    dependent_indices: tuple[int, ...]
    independent_indices: tuple[int, ...]


def classify_piecemeal_experiment(
    candidates: Iterable[DAG], left: str, right: str, *, intervene: str | None = None,
) -> PiecemealExperiment:
    """Predict the two possible (in)dependence outcomes for a pair of variables.

    Matiasz et al. (2021), §III, analyze possible direct-edge states to guide
    two-variable experiments. Here the caller supplies the compatible DAGs.
    With a randomizing intervention at one endpoint, graphical dependence
    is assessed under faithfulness in the corresponding manipulated DAG.
    """
    graphs = _candidate_graphs(candidates)
    if any(not isinstance(graph, DAG) for graph in graphs):
        raise GraphValidationError("pairwise degrees of freedom require DAG candidates")
    positions = node_positions(graphs[0].topology.nodes)
    a, b = normalize_pair((left, right), positions, relation="measured pair")
    if intervene is not None and intervene not in (a, b):
        raise GraphValidationError("choose one of the two measured variables for intervention")
    targets = frozenset(() if intervene is None else (intervene,))
    states: set[_EdgeState] = set()
    dependent: list[int] = []
    independent: list[int] = []
    for index, graph in enumerate(graphs):
        arrows = graph.topology.directed
        if (a, b) in arrows:
            states.add("forward")
        elif (b, a) in arrows:
            states.add("backward")
        else:
            states.add("absent")
        destination = independent if m_separated(_intervene(graph, targets), a, b) else dependent
        destination.append(index)
    return PiecemealExperiment(
        tuple(state for state in _EDGE_STATES if state in states), tuple(dependent), tuple(independent),
    )
