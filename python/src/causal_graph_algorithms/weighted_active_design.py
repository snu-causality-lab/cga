"""Weighted atomic search with an exact known-target intervention oracle.

Choo and Shiragur (ICML 2023), Equation 2 and Algorithms 1–2.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TypeAlias

from ._validation import node_positions, require_vertex
from .active_design import PerfectInterventionState
from .adaptive_intervention import balanced_clique_separator, undirected_chain_components
from .chordal import chordal_elimination_forest
from .dag_enumeration import _undirected_components
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .experimental_design import _intervention_weights
from .intervention_verification import _minimum_cover_plan, covered_edges
from .subgraph import induced_subgraph


_Arrow: TypeAlias = tuple[str, str]
_Oracle: TypeAlias = Callable[[tuple[str, ...]], Iterable[_Arrow]]


def _state_weights(
    state: PerfectInterventionState, costs: Mapping[str, int | Fraction] | None,
) -> dict[str, Fraction]:
    if not isinstance(state, PerfectInterventionState):
        raise GraphValidationError("weighted design requires a perfect intervention state")
    return _intervention_weights(state.nodes, costs)


def worst_case_atomic_verification_cost(
    state: PerfectInterventionState,
    *,
    costs: Mapping[str, int | Fraction] | None = None,
) -> Fraction:
    """Compute max over compatible DAGs of their minimum atomic verification costs.

    From an observational state this is the ICML 2023 Equation 2 benchmark
    for atomic interventions. For a state with prior experiments, only
    covered edges still unoriented in that state require verification.
    """
    weights = _state_weights(state, costs)
    lines = {
        frozenset((a, b)) for a, left, b, right in state.essential_graph.topology.edges
        if left is right is Mark.TAIL
    }
    if not lines:
        return Fraction()
    return max(
        _minimum_cover_plan(
            state.nodes,
            (edge for edge in covered_edges(dag) if frozenset(edge) in lines),
            weights,
        ).total_cost
        for dag in state.iter_compatible_dags()
    )


def _parts(
    graph: EndpointMarkedGraph, retained: Iterable[str],
) -> tuple[tuple[str, ...], ...]:
    raw = induced_subgraph(graph, retained)
    leaders = _undirected_components({
        node: set(raw.undirected_neighbors(node)) for node in raw.nodes
    })
    groups: dict[str, list[str]] = {}
    for node in raw.nodes:
        groups.setdefault(leaders[node], []).append(node)
    return tuple(tuple(group) for group in groups.values())


@dataclass(frozen=True, slots=True)
class WeightedInterventionRun:
    """Current state and separate singletons in execution order."""

    state: PerfectInterventionState
    targets: tuple[str, ...]
    total_cost: Fraction


class _WeightedSearch:
    def __init__(
        self,
        state: PerfectInterventionState,
        oracle: _Oracle,
        weights: Mapping[str, Fraction],
    ) -> None:
        self.state = state
        self.oracle = oracle
        self.weights = weights
        self.targets: list[str] = []

    def intervene(self, vertices: Iterable[str]) -> None:
        for vertex in vertices:
            if self.state.dag_count == 1:
                return
            if vertex in self.targets:
                continue
            target = (vertex,)
            self.state = self.state.observe((target,), (self.oracle(target),))
            self.targets.append(vertex)

    def resolve_dangling(self, pivot: str) -> None:
        component = next(
            (graph for graph in undirected_chain_components(self.state.essential_graph)
             if pivot in graph.nodes),
            None,
        )
        if component is None:
            return
        neighbors = component.undirected_neighbors(pivot)
        branches = [
            induced_subgraph(component, neighbors.intersection(vertices))
            for vertices in _parts(component, (v for v in component.nodes if v != pivot))
        ]
        threshold = sum((
            max(sum((self.weights[v] for v in bag.members), Fraction())
                for bag in chordal_elimination_forest(branch).bags)
            for branch in branches
        ), Fraction())
        if self.weights[pivot] <= threshold:
            self.intervene((pivot,))
            return

        for branch in branches:
            while len(branch.edges) < len(branch.nodes) * (len(branch.nodes) - 1) // 2:
                separator = balanced_clique_separator(branch)
                self.intervene(separator)
                if self.state.dag_count == 1:
                    return
                updated = self.state.essential_graph.topology
                excluded = set(separator)
                remaining = tuple(v for v in branch.nodes if v not in excluded)
                parents = set().union(*(updated.directed_parents(v) for v in separator))
                children = set().union(*(updated.directed_children(v) for v in separator))
                upstream = [
                    group for group in _parts(updated, remaining)
                    if parents.intersection(group) and not children.intersection(group)
                ]
                if len(upstream) > 1:
                    raise RuntimeError("multiple upstream components after the clique intervention")
                # Lemma D.2 isolates the component still containing the
                # source, unless it was already in the intervened clique.
                branch = induced_subgraph(branch, upstream[0] if upstream else ())
            self.intervene(branch.nodes)

    def result(self) -> WeightedInterventionRun:
        return WeightedInterventionRun(
            self.state, tuple(self.targets),
            sum((self.weights[vertex] for vertex in self.targets), Fraction()),
        )


def resolve_dangling_interventions(
    state: PerfectInterventionState,
    pivot: str,
    observe_cut: _Oracle,
    *,
    costs: Mapping[str, int | Fraction] | None = None,
) -> WeightedInterventionRun:
    """Run the ICML 2023 ResolveDangling procedure for a given pivot.

    For each singleton target tuple, `observe_cut` returns all oriented
    crossing edges. The pivot is chosen when its cost is no greater than
    the sum of maximum clique weights in its neighboring branches. Otherwise
    the procedure searches each such branch with balanced clique separators.
    """
    weights = _state_weights(state, costs)
    require_vertex(node_positions(state.nodes), pivot)
    search = _WeightedSearch(state, observe_cut, weights)
    search.resolve_dangling(pivot)
    return search.result()


def weighted_atomic_intervention_search(
    state: PerfectInterventionState,
    observe_cut: _Oracle,
    *,
    costs: Mapping[str, int | Fraction] | None = None,
) -> WeightedInterventionRun:
    """Run the atomic weighted search of Choo and Shiragur, ICML 2023.

    The callback sees each proposed singleton target tuple and supplies its
    perfect-intervention cut directions. Selection uses the current graph
    and nonnegative rational vertex costs. The exact candidate state has
    its own enumeration limit.
    """
    weights = _state_weights(state, costs)
    positions = node_positions(state.nodes)
    search = _WeightedSearch(state, observe_cut, weights)
    while search.state.dag_count > 1:
        before = search.state.dag_count
        for component in undirected_chain_components(search.state.essential_graph):
            separator = balanced_clique_separator(component)
            pivot = max(separator, key=lambda v: (weights[v], -positions[v]))
            search.intervene(v for v in separator if v != pivot)
            search.resolve_dangling(pivot)
        if search.state.dag_count == before:
            raise RuntimeError("weighted search did not resolve an unoriented edge in this phase")
    return search.result()
