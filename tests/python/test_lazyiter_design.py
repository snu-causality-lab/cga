"""Replays of the cost-constrained singleton batches in LazyIter §5.2."""

from fractions import Fraction
from itertools import combinations

import pytest

from causal_graph_algorithms import CPDAG, EndpointMarkedGraph, GraphValidationError, Mark
from causal_graph_algorithms.active_design import PerfectInterventionState
from causal_graph_algorithms.lazyiter_design import find_budgeted_singleton_design
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def _cpdag(text):
    return CPDAG.from_graph(EndpointMarkedGraph.from_text(text))


def _guaranteed(state, targets):
    return min(
        sum(left is Mark.ARROW or right is Mark.ARROW
            for _, left, _, right in outcome.essential_graph.topology.edges)
        for outcome in state.partition(targets)
    )


def test_lazyiter_author_example_guarantees_eight_orientations():
    # https://github.com/teshnizi/LazyIter#usage
    lines = (
        (0, 1), (0, 3), (0, 6), (1, 3), (2, 4), (2, 5),
        (3, 5), (3, 6), (4, 5), (4, 6), (5, 6),
    )
    graph = CPDAG.from_graph(EndpointMarkedGraph(
        nodes=map(str, range(7)),
        edges=((str(a), Mark.TAIL, str(b), Mark.TAIL) for a, b in lines),
    ))
    state = PerfectInterventionState.from_cpdag(graph)
    costs = {vertex: (1 if vertex in {"0", "4"} else 3) for vertex in graph.topology.nodes}
    result = find_budgeted_singleton_design(graph, 2, costs=costs)
    assert state.dag_count == 22
    assert result.targets == (("0",), ("4",))
    assert result.total_cost == 2
    assert result.guaranteed_orientations == _guaranteed(state, result.targets) == 8


def test_lazyiter_counts_separate_experiments_instead_of_a_joint_intervention():
    graph = _cpdag("A --- B; A --- C; B --- C")
    state = PerfectInterventionState.from_cpdag(graph)
    result = find_budgeted_singleton_design(
        graph, Fraction(3, 2), costs={"A": Fraction(1, 2), "B": 1, "C": 2},
    )
    assert result.targets == (("A",), ("B",))
    assert result.guaranteed_orientations == _guaranteed(state, result.targets) == 3
    assert _guaranteed(state, (("A", "B"),)) == 2
    assert result.total_cost == Fraction(3, 2)


def test_lazyiter_small_chordal_graph_matches_every_feasible_batch():
    graph = _cpdag("A --- B; A --- C; B --- C; B --- D; C --- D")
    costs = {"A": 1, "B": 2, "C": 3, "D": 2}
    state = PerfectInterventionState.from_cpdag(graph)
    nodes = graph.topology.nodes
    batches = [tuple((v,) for v in batch)
               for size in range(len(nodes) + 1) for batch in combinations(nodes, size)]
    scores = [(batch, sum(costs[v] for v, in batch), _guaranteed(state, batch))
              for batch in batches]
    for budget in range(9):
        selected, cost, guaranteed = min(
            (row for row in scores if row[1] <= budget),
            key=lambda row: (-row[2], row[1], len(row[0]), row[0]),
        )
        result = find_budgeted_singleton_design(graph, budget, costs=costs)
        assert (result.targets, result.total_cost, result.guaranteed_orientations) == (
            selected, cost, guaranteed,
        )


def test_lazyiter_empty_batch_and_free_experiments():
    graph = _cpdag("A --- B; B --- C")
    empty = find_budgeted_singleton_design(graph, 0)
    assert (empty.targets, empty.total_cost, empty.guaranteed_orientations) == ((), 0, 0)
    free = find_budgeted_singleton_design(graph, 0, costs={"B": 0})
    assert (free.targets, free.total_cost, free.guaranteed_orientations) == ((("B",),), 0, 2)
    isolate = find_budgeted_singleton_design(_cpdag("A"), 0, costs={"A": 0})
    assert isolate.targets == ()


def test_lazyiter_rejects_invalid_domain_or_impossible_search_limit():
    graph = _cpdag("A --- B; B --- C")
    with pytest.raises(GraphValidationError, match="connected"):
        find_budgeted_singleton_design(_cpdag("A --- B; C"), 1)
    with pytest.raises(GraphValidationError, match="undirected"):
        find_budgeted_singleton_design(_cpdag("A --> B; C --> B"), 1)
    with pytest.raises(GraphValidationError, match="nonnegative"):
        find_budgeted_singleton_design(graph, -1)
    with pytest.raises(GraphValidationError, match="mapping"):
        find_budgeted_singleton_design(graph, 2, costs=[("A", 1)])
    with pytest.raises(SearchBudgetExceeded, match="max_states"):
        find_budgeted_singleton_design(graph, 2, max_states=1)
