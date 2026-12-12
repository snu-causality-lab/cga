from itertools import combinations

import pytest

from causal_graph_algorithms import CPDAG, EndpointMarkedGraph, Mark
from causal_graph_algorithms.active_design import PerfectInterventionState
from causal_graph_algorithms.adaptive_intervention import (
    balanced_clique_separator,
    choose_r_adaptive_interventions,
)
from causal_graph_algorithms.errors import GraphValidationError


def test_balanced_clique_separator_on_chordal_graph():
    graph = EndpointMarkedGraph.from_text(
        "A --- B; A --- C; B --- C; B --- D; C --- D; D --- E; E --- F",
    )
    cut = set(balanced_clique_separator(graph))
    assert all(graph.edge(left, right) == (Mark.TAIL, Mark.TAIL) for left, right in combinations(cut, 2))
    remaining = set(graph.nodes) - cut
    while remaining:
        start = remaining.pop()
        component = {start}
        stack = [start]
        while stack:
            left = stack.pop()
            neighbors = {right for right in remaining if graph.edge(left, right) is not None}
            component |= neighbors
            remaining -= neighbors
            stack.extend(neighbors)
        assert 2 * len(component) <= len(graph.nodes)


def test_r_round_tree_policy_from_observed_cut_orientations():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; B --- C; C --- D; D --- E"))
    initial = PerfectInterventionState.from_cpdag(graph)
    assert choose_r_adaptive_interventions(initial, rounds=1) == graph.topology.nodes
    for dag in initial.iter_compatible_dags():
        state = initial
        for round_index in range(2):
            targets = choose_r_adaptive_interventions(state, rounds=2, round_index=round_index)
            observed = tuple(
                tuple((a, b) for a, b in dag.topology.directed if (a == target) != (b == target))
                for target in targets
            )
            state = state.observe(targets, observed)
        assert state.dag_count == 1
        assert next(state.iter_compatible_dags()).topology.directed == dag.topology.directed
    with pytest.raises(GraphValidationError):
        choose_r_adaptive_interventions(initial, rounds=1, round_index=1)


def test_r_round_search_targets_clique_component_in_first_round():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; A --- C; B --- C"))
    state = PerfectInterventionState.from_cpdag(graph)
    assert choose_r_adaptive_interventions(state, rounds=2) == ("A", "B", "C")
