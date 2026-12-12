from fractions import Fraction

import pytest

from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, DAG
from causal_graph_algorithms.graph_surgery import graph_surgery_candidates
from causal_graph_algorithms.separator_search import SearchBudgetExceeded
from tests.python.id_oracles import evaluate_probability_expression


def test_graph_surgery_figure_2_uses_the_prediction_target_as_an_action():
    graph = AcyclicDirectedBidirectedGraph.from_text("X -> T -> Y; X <-> T")
    candidates = graph_surgery_candidates(graph, target="T", mutable="X")
    assert len(candidates) == 1
    candidate, = candidates
    assert candidate.interventions == ("X", "T")
    assert candidate.conditioned_on == ("Y",)
    assert candidate.kernel_outcomes == ("Y",)
    assert {"T", "Y"} <= candidate.formula.free_variables <= {"X", "T", "Y"}

    # T and X are associated. P(Y=1|T) equals 1/4 or 3/4, so normalizing
    # the two interventional likelihoods gives 3/4 for T=1 at either X.
    table = tuple(
        ((x, t, y), Fraction(3 if x == t else 1, 8) * Fraction(3 if y == t else 1, 4))
        for x in (0, 1) for t in (0, 1) for y in (0, 1)
    )
    for x in (0, 1):
        assert evaluate_probability_expression(
            candidate.formula, node_labels=graph.topology.nodes, table=table,
            environment={"X": x, "T": 1, "Y": 1},
        ) == Fraction(3, 4)


def test_graph_surgery_handles_unconditional_and_mutable_target_queries():
    graph = DAG.from_text("X -> T -> Y")
    candidates = graph_surgery_candidates(graph, target="T", mutable="X")
    assert any(candidate.conditioned_on == () and "T" not in candidate.interventions
               for candidate in candidates)
    candidates = graph_surgery_candidates(graph, target="T", mutable="T")
    assert all("T" in candidate.interventions for candidate in candidates)
    assert any(candidate.conditioned_on == ("Y",) for candidate in candidates)
    with pytest.raises(SearchBudgetExceeded):
        graph_surgery_candidates(graph, target="T", max_conditioning_sets=2)
