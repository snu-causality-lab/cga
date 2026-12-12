from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations

import pytest

from causal_graph_algorithms import CPDAG, EndpointMarkedGraph, GraphValidationError
from causal_graph_algorithms.intervention_cut_configurations import enumerate_intervention_cut_configurations
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def test_cut_orientations_count_matches_permutations_on_a_complete_component():
    nodes = ("Z", "B", "Y", "A")
    pairs = tuple(combinations(nodes, 2))
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("; ".join(f"{a} --- {b}" for a, b in pairs)))
    targets = frozenset(("Z", "Y"))
    crossing = tuple((a, b) for a, b in pairs if (a in targets) != (b in targets))
    expected = Counter(
        tuple((a, b) if order.index(a) < order.index(b) else (b, a) for a, b in crossing)
        for order in permutations(nodes)
    )

    outcomes = enumerate_intervention_cut_configurations(graph, targets=targets)
    assert {row.orientations: row.dag_count for row in outcomes} == expected
    assert sum((row.prior_mass for row in outcomes), Fraction()) == 1
    assert all(row.prior_mass == Fraction(row.dag_count, 24) for row in outcomes)


def test_cut_configurations_reject_new_colliders_and_keep_no_cut_outcome():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; B --- C"))
    outcomes = enumerate_intervention_cut_configurations(graph, targets="B")
    assert {row.orientations for row in outcomes} == {
        (("A", "B"), ("B", "C")), (("B", "A"), ("B", "C")), (("B", "A"), ("C", "B")),
    }
    assert all(row.dag_count == 1 for row in outcomes)
    no_cut, = enumerate_intervention_cut_configurations(graph, targets=graph.topology.nodes)
    assert no_cut.orientations == ()
    assert no_cut.dag_count == 3
    with pytest.raises(SearchBudgetExceeded, match="cut configurations"):
        enumerate_intervention_cut_configurations(graph, targets="B", max_configurations=3)


def test_cut_configurations_require_one_undirected_chordal_component():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; C"))
    with pytest.raises(GraphValidationError, match="connected"):
        enumerate_intervention_cut_configurations(graph, targets="B")
