import pytest

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    DAG,
    DirectedBidirectedGraph,
    GraphValidationError,
    MissingnessGraph,
    iter_m_adjustment_sets,
    m_adjustment_set_is_valid,
)


def _mgraph(nodes, arrows, responses, *, bidirected=()):
    graph = DirectedBidirectedGraph(nodes=nodes, directed=arrows, bidirected=bidirected)
    view = AcyclicDirectedBidirectedGraph.from_graph(graph) if bidirected else DAG.from_graph(graph)
    return MissingnessGraph(view, responses)


def test_saadati_tian_figure_3_lists_both_published_m_adjustment_sets():
    graph = _mgraph(
        ("V1", "V2", "R1", "R2", "X", "Y"),
        (("V2", "R1"), ("V2", "R2"), ("V2", "X"), ("V1", "X"),
         ("V1", "Y"), ("X", "Y")),
        {"V1": "R1", "V2": "R2"},
    )
    assert list(iter_m_adjustment_sets(graph, "X", "Y")) == [("V1",), ("V1", "V2")]
    assert not m_adjustment_set_is_valid(graph, "X", "Y", ("V2",))
    assert list(iter_m_adjustment_sets(graph, "X", "Y", allowed="V2")) == []


def test_isolated_response_of_a_forbidden_mediator_does_not_block_empty_output():
    graph = _mgraph(("X", "M", "Y", "R"), (("X", "M"), ("M", "Y")), {"M": "R"})
    assert m_adjustment_set_is_valid(graph, "X", "Y")
    assert not m_adjustment_set_is_valid(graph, "X", "Y", "M")
    assert list(iter_m_adjustment_sets(graph, "X", "Y")) == [()]


def test_condition_d_checks_treatments_that_are_ancestors_of_response_indicators():
    graph = _mgraph(
        ("U", "X", "Y", "R"),
        (("U", "X"), ("U", "Y"), ("X", "Y"), ("X", "R")),
        {"Y": "R"},
    )
    assert not m_adjustment_set_is_valid(graph, "X", "Y", "U")
    assert list(iter_m_adjustment_sets(graph, "X", "Y")) == []


def test_condition_c_checks_the_outcomes_own_response_given_treatment():
    graph = _mgraph(
        ("X", "Y", "R"), (("X", "Y"), ("Y", "R")), {"Y": "R"},
    )
    assert not m_adjustment_set_is_valid(graph, "X", "Y")
    assert list(iter_m_adjustment_sets(graph, "X", "Y")) == []


def test_bidirected_backdoor_edges_are_retained_in_the_adjustment_graph():
    graph = _mgraph(
        ("X", "Y"), (("X", "Y"),), {}, bidirected=(("X", "Y"),),
    )
    assert not m_adjustment_set_is_valid(graph, "X", "Y")


def test_m_adjustment_rejects_indicators_as_query_variables():
    graph = _mgraph(("X", "Y", "R"), (("X", "Y"),), {"Y": "R"})
    with pytest.raises(GraphValidationError, match="substantive"):
        m_adjustment_set_is_valid(graph, "X", "Y", "R")
