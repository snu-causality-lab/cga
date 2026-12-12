from fractions import Fraction

import pytest

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph, EndpointMarkedGraph, GraphValidationError,
)
from causal_graph_algorithms.assignment_and_approximate_design import (
    assignment_covering_intervention_design,
    find_minimum_cost_approximate_separating_design,
    uncovered_intervention_assignments,
)
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def test_assignment_cover_requires_every_parent_value_without_touching_the_district():
    graph = AcyclicDirectedBidirectedGraph.from_text("A -> B; B <-> C")
    alphabet = ("low", "high")
    design = assignment_covering_intervention_design(graph, alphabet=alphabet)
    assert design == ((), (("A", "low"),), (("A", "high"),))
    assert uncovered_intervention_assignments(graph, design, alphabet=alphabet) == ()

    missing = uncovered_intervention_assignments(graph, (*design[:2], (("A", "high"), ("B", "low"))), alphabet=alphabet)
    assert tuple((row.untouched, row.parent_values) for row in missing) == (
        (("B",), (("A", "high"),)), (("B", "C"), (("A", "high"),)),
    )
    with pytest.raises(GraphValidationError):
        uncovered_intervention_assignments(graph, ((("A", "invalid"),),), alphabet=alphabet)
    with pytest.raises(SearchBudgetExceeded):
        assignment_covering_intervention_design(graph, alphabet=alphabet, max_requirements=5)


def test_approximate_separation_uses_strict_epsilon_n_squared():
    graph = EndpointMarkedGraph.from_text("A --- B; B --- C; C --- D; D --- E; E --- A")
    assert find_minimum_cost_approximate_separating_design(
        graph, experiments=1, epsilon=Fraction(1, 25),
    ) is None
    plan = find_minimum_cost_approximate_separating_design(
        graph, experiments=1, epsilon=Fraction(2, 25), costs={"B": 3, "D": 3},
    )
    assert plan is not None
    assert plan.total_cost == 2
    assert len(plan.targets) == len(plan.unseparated_edges) == 1
    assert set(plan.targets[0]) <= {"A", "C", "E"}

    with pytest.raises(SearchBudgetExceeded):
        find_minimum_cost_approximate_separating_design(
            graph, experiments=4, epsilon=Fraction(1, 25), max_states=40,
        )


def test_approximate_separation_allows_no_experiments_when_already_feasible():
    graph = EndpointMarkedGraph.from_text("A --- B")
    plan = find_minimum_cost_approximate_separating_design(
        graph, experiments=0, epsilon=Fraction(1, 2),
    )
    assert plan is not None
    assert plan.targets == ()
    assert plan.unseparated_edges == (("A", "B"),)


def test_zero_vertex_separation_has_zero_threshold():
    assert find_minimum_cost_approximate_separating_design(
        EndpointMarkedGraph(nodes=()), experiments=0, epsilon=Fraction(1, 2),
    ) is None
