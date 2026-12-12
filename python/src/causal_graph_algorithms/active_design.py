"""Exact graph-oracle scores for known perfect-intervention targets."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import InitVar, dataclass
from fractions import Fraction
from math import fsum, log, prod
from typing import Literal, TypeAlias

from ._validation import node_positions, normalize_pair, normalize_seeds
from .cpdag_sampling import count_cpdag_dags
from .dag_enumeration import iter_dag_extensions
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .interventional_essential_graph import dag_interventional_essential_graph
from .pdag import CPDAG, PDAG
from .separator_search import SearchBudgetExceeded

_Edge: TypeAlias = tuple[str, str]
_Arrows: TypeAlias = frozenset[_Edge]
InterventionTarget: TypeAlias = str | Iterable[str]
InterventionSignature: TypeAlias = tuple[tuple[_Edge, ...], ...]
SingletonCriterion: TypeAlias = Literal["minimax", "entropy", "opt_single"]
_TOKEN = object()


def _count_unoriented(graph: PDAG) -> int:
    return sum(a_mark is b_mark is Mark.TAIL for _, a_mark, _, b_mark in graph.topology.edges)


def _entropy_product(counts: Iterable[int]) -> int:
    # For a fixed total, entropy decreases as this product increases.
    return prod(count**count for count in counts)


def _essential_graph(
    reference: PDAG, candidates: tuple[_Arrows, ...],
) -> PDAG:
    # All compatible DAGs have the same skeleton. A unanimous arrow remains
    # directed; every edge with both possible orientations becomes a line.
    agreed = frozenset.intersection(*candidates)
    edges = (
        (a, Mark.ARROW if (b, a) in agreed else Mark.TAIL,
         b, Mark.ARROW if (a, b) in agreed else Mark.TAIL)
        for a, _, b, _ in reference.topology.edges
    )
    return PDAG.from_graph(EndpointMarkedGraph(nodes=reference.topology.nodes, edges=edges))


@dataclass(frozen=True, slots=True)
class InterventionOutcome:
    """Compatible DAG count and agreed orientations for one possible result."""

    cut_orientations: InterventionSignature
    dag_count: int
    essential_graph: PDAG


@dataclass(frozen=True, slots=True)
class PerfectInterventionState:
    """Finite compatible DAG class after exact known-target interventions."""

    observational_graph: CPDAG
    essential_graph: PDAG
    _candidates: tuple[_Arrows, ...]
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("construct an intervention state with from_cpdag")

    @classmethod
    def from_cpdag(cls, graph: CPDAG, *, max_dags: int = 100_000) -> PerfectInterventionState:
        """Enumerate the initial observational class within a hard DAG limit."""
        if not isinstance(graph, CPDAG):
            raise GraphValidationError("intervention design requires a validated CPDAG")
        if type(max_dags) is not int or max_dags < 1:
            raise GraphValidationError("max_dags must be a positive integer")
        if count_cpdag_dags(graph) > max_dags:
            raise SearchBudgetExceeded(f"DAG class exceeds max_dags={max_dags}")
        candidates = tuple(frozenset(dag.topology.directed) for dag in iter_dag_extensions(graph))
        return cls(graph, PDAG.from_graph(graph.topology), candidates, _token=_TOKEN)

    @property
    def nodes(self) -> tuple[str, ...]:
        return self.essential_graph.topology.nodes

    @property
    def dag_count(self) -> int:
        return len(self._candidates)

    def iter_compatible_dags(self) -> Iterator[DAG]:
        """Yield every compatible DAG in the initial enumeration order."""
        for arrows in self._candidates:
            yield DAG.from_graph(DirectedBidirectedGraph(nodes=self.nodes, directed=arrows))

    def _groups(self, targets: Iterable[InterventionTarget]) -> dict[
        InterventionSignature, list[_Arrows],
    ]:
        if isinstance(targets, (str, bytes)):
            raise GraphValidationError("supply a collection of intervention target sets")
        positions = node_positions(self.nodes)
        try:
            regimes = tuple(normalize_seeds(positions, target) for target in targets)
        except TypeError as error:
            raise GraphValidationError("intervention target sets must be iterable") from error
        edges = tuple((a, b) for a, _, b, _ in self.essential_graph.topology.edges)
        cut_edges = tuple(
            tuple((a, b) for a, b in edges if (a in regime) != (b in regime))
            for regime in regimes
        )
        groups: dict[InterventionSignature, list[_Arrows]] = {}
        for arrows in self._candidates:
            signature = tuple(
                tuple((a, b) if (a, b) in arrows else (b, a) for a, b in cut)
                for cut in cut_edges
            )
            groups.setdefault(signature, []).append(arrows)
        return groups

    def partition(self, targets: Iterable[InterventionTarget]) -> tuple[InterventionOutcome, ...]:
        """Partition by the oriented crossing edges revealed by each experiment.

        Supply one target set per experiment. A string inside the collection
        denotes a singleton experiment. The empty collection describes a
        batch with no experiments.
        """
        groups = self._groups(targets)
        return tuple(
            InterventionOutcome(signature, len(candidates),
                                _essential_graph(self.essential_graph, tuple(candidates)))
            for signature, candidates in sorted(groups.items())
        )

    def observe(
        self, targets: Iterable[InterventionTarget],
        cut_orientations: Iterable[Iterable[_Edge]],
    ) -> PerfectInterventionState:
        """Retain the DAGs consistent with one coherent joint observation."""
        positions = node_positions(self.nodes)
        try:
            observed = tuple(
                frozenset(normalize_pair(edge, positions, relation="cut orientation")
                          for edge in orientation)
                for orientation in cut_orientations
            )
        except TypeError as error:
            raise GraphValidationError("cut orientations must be given per experiment") from error
        for signature, candidates in self._groups(targets).items():
            if tuple(frozenset(edges) for edges in signature) == observed:
                matched = tuple(candidates)
                return PerfectInterventionState(
                    self.observational_graph, _essential_graph(self.essential_graph, matched),
                    matched, _token=_TOKEN,
                )
        raise GraphValidationError("cut orientations are inconsistent with the intervention state")

    def expected_new_orientations(self, targets: Iterable[InterventionTarget]) -> Fraction:
        """Expected new directions for the uniform distribution over compatible DAGs."""
        unoriented = _count_unoriented(self.essential_graph)
        resolved_sum = sum(
            outcome.dag_count * (unoriented - _count_unoriented(outcome.essential_graph))
            for outcome in self.partition(targets)
        )
        return Fraction(resolved_sum, self.dag_count)


@dataclass(frozen=True, slots=True)
class SingletonInterventionScore:
    vertex: str
    worst_remaining_dags: int
    entropy: float
    worst_unoriented_edges: int


def score_single_interventions(state: PerfectInterventionState) -> tuple[SingletonInterventionScore, ...]:
    """Evaluate the He–Geng and OptSingle objectives in graph vertex order."""
    scores = []
    for vertex in state.nodes:
        outcomes = state.partition((vertex,))
        masses = tuple(outcome.dag_count / state.dag_count for outcome in outcomes)
        scores.append(SingletonInterventionScore(
            vertex,
            max(outcome.dag_count for outcome in outcomes),
            -fsum(mass * log(mass) for mass in masses),
            max(_count_unoriented(outcome.essential_graph) for outcome in outcomes),
        ))
    return tuple(scores)


def choose_singleton_intervention(
    state: PerfectInterventionState, *, criterion: SingletonCriterion = "minimax",
) -> str | None:
    """Choose one singleton using graph order to break equal scores."""
    if criterion not in ("minimax", "entropy", "opt_single"):
        raise GraphValidationError(f"unknown singleton criterion: {criterion!r}")
    if state.dag_count == 1:
        return None
    if criterion == "entropy":
        return min(state.nodes, key=lambda v: _entropy_product(map(len, state._groups((v,)).values())))
    scores = score_single_interventions(state)
    if criterion == "opt_single":
        return min(scores, key=lambda score: score.worst_unoriented_edges).vertex
    return min(scores, key=lambda score: score.worst_remaining_dags).vertex


@dataclass(frozen=True, slots=True)
class SingletonInterventionDesign:
    targets: tuple[tuple[str], ...]
    expected_new_orientations: Fraction


def greedy_singleton_design(
    state: PerfectInterventionState, budget: int,
) -> SingletonInterventionDesign:
    """Choose up to budget separate singleton experiments by exact expected gain."""
    if type(budget) is not int or budget < 0:
        raise GraphValidationError("budget must be a nonnegative integer")
    remaining = dict.fromkeys(state.nodes)
    targets: list[tuple[str]] = []
    value = Fraction()
    for _ in range(min(budget, len(remaining))):
        vertex, best = max(
            ((v, state.expected_new_orientations((*targets, (v,)))) for v in remaining),
            key=lambda candidate: candidate[1],
        )
        if best == value:
            break
        targets.append((vertex,))
        del remaining[vertex]
        value = best
    return SingletonInterventionDesign(tuple(targets), value)


def count_interventional_dags(dag: DAG, targets: Iterable[InterventionTarget]) -> int:
    """Count a represented I-MEC by Clique-Picking on its undirected components."""
    essential = dag_interventional_essential_graph(dag, targets)
    topology = essential.topology
    # Theorem 5 of Wienöbst et al. reduces the I-MEC count to independent
    # chordal components. Their disjoint union is an observational CPDAG.
    components = CPDAG.from_graph(EndpointMarkedGraph(
        nodes=topology.nodes,
        edges=(edge for edge in topology.edges if edge[1] is edge[3] is Mark.TAIL),
    ))
    return count_cpdag_dags(components)
