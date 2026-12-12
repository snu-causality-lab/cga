"""Tests of Choo–Shiragur's weighted atomic graph search."""

from fractions import Fraction

import pytest

from causal_graph_algorithms import CPDAG, DAG, DirectedBidirectedGraph, GraphValidationError
from causal_graph_algorithms.active_design import PerfectInterventionState
from causal_graph_algorithms.weighted_active_design import (
    resolve_dangling_interventions,
    weighted_atomic_intervention_search,
    worst_case_atomic_verification_cost,
)


def _dag(nodes, arrows):
    return DAG.from_graph(DirectedBidirectedGraph(nodes=nodes, directed=arrows))


def _cut_oracle(graph, history):
    def reveal(targets):
        history.append(targets)
        return tuple(edge for edge in graph.topology.directed
                     if (edge[0] in targets) != (edge[1] in targets))
    return reveal


def _truthful_orientation(graph, state):
    assert state.dag_count == 1
    assert set(next(state.iter_compatible_dags()).topology.directed) == set(graph.topology.directed)


def test_worst_verification_cost_is_max_over_current_candidates():
    # Root at C has three covered edges, all alternatives have one.
    graph = _dag(("A", "B", "C", "D"), (("C", "A"), ("C", "B"), ("C", "D")))
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(graph))
    costs = {"A": Fraction(1, 2), "B": 2, "C": 10, "D": 3}
    assert state.dag_count == 4
    assert worst_case_atomic_verification_cost(state, costs=costs) == Fraction(11, 2)
    observed = state.observe(("A",), ((("C", "A"),),))
    assert observed.dag_count == 3
    assert worst_case_atomic_verification_cost(observed, costs=costs) == 5
    identified = state.observe(("A",), ((("A", "C"),),))
    assert identified.dag_count == 1
    assert worst_case_atomic_verification_cost(identified, costs=costs) == 0


def test_weighted_search_uses_feedback_and_skips_expensive_star_center():
    graph = _dag(("A", "B", "C", "D"), (("C", "A"), ("C", "B"), ("C", "D")))
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(graph))
    history = []
    result = weighted_atomic_intervention_search(
        state, _cut_oracle(graph, history), costs={"C": 100},
    )
    _truthful_orientation(graph, result.state)
    assert set(result.targets) == {"A", "B", "D"}
    assert history == [(target,) for target in result.targets]
    assert result.total_cost == 3


def test_resolve_dangling_uses_incoming_component_after_separator():
    nodes = ("V", "A", "B", "C", "D", "E")
    root_arrows = tuple(("V", vertex) for vertex in nodes[1:])
    graph = _dag(nodes, (*root_arrows, ("A", "B"), ("B", "C")))
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(graph))
    history = []
    result = resolve_dangling_interventions(
        state, "V", _cut_oracle(graph, history), costs={"V": 100},
    )
    # The separator is the clique {B,C}. Its incoming component
    # contains A, which the policy targets before the singleton branches.
    assert result.targets == ("B", "C", "A", "D", "E")
    assert history == [(target,) for target in result.targets]
    assert result.total_cost == 5
    assert result.state.essential_graph.topology.directed_children("V") == frozenset(nodes[1:])


def test_weighted_search_rejects_inconsistent_feedback():
    graph = _dag(("A", "B"), (("A", "B"),))
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(graph))
    with pytest.raises(GraphValidationError, match="inconsistent"):
        weighted_atomic_intervention_search(state, lambda targets: ())
