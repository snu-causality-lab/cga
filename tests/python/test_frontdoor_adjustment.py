import pytest

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    DAG,
    FrontdoorAdjustmentDomainError,
    find_frontdoor_adjustment_set,
    frontdoor_adjustment_set_is_valid,
)


def test_wienobst_frontdoor_figure_2():
    # Wienöbst, van der Zander and Liśkiewicz (2024), Figure 2.
    dag = DAG.from_text("""
        X -> A -> B -> C -> Y
        U1 -> X
        U1 -> Y
        U2 -> X
        U2 -> C
        U3 -> B
        U3 -> Y
        D -> A
        D -> U4 -> Y
    """)
    observed_candidates = ("A", "B", "C", "D")
    assert find_frontdoor_adjustment_set(
        dag, interventions="X", outcomes="Y", allowed=observed_candidates,
    ) == frozenset({"A", "D"})
    assert find_frontdoor_adjustment_set(
        dag, interventions="X", outcomes="Y", allowed=observed_candidates, required="D",
    ) == frozenset({"A", "D"})
    assert find_frontdoor_adjustment_set(
        dag, interventions="X", outcomes="Y", allowed=observed_candidates, required="B",
    ) is None
    assert find_frontdoor_adjustment_set(
        dag, interventions="X", outcomes="Y", allowed=("A", "B", "C"),
    ) is None


def test_wienobst_frontdoor_figure_1iii_checks_the_whole_set():
    # In Figure 1(iii), A works alone, and B and C can be added only together.
    dag = DAG.from_text("""
        X -> A -> Y
        U -> X
        U -> Y
        D -> B -> Y
        D -> C -> Y
    """)
    for candidate in (("A",), ("A", "B", "C")):
        assert frontdoor_adjustment_set_is_valid(
            dag, interventions="X", outcomes="Y", adjustment=iter(candidate),
        )
    for candidate in (("A", "B"), ("A", "C"), ("B", "C")):
        assert not frontdoor_adjustment_set_is_valid(
            dag, interventions="X", outcomes="Y", adjustment=candidate,
        )


def test_frontdoor_resumes_deferred_search_when_candidate_becomes_forbidden():
    dag = DAG.from_text("""
        X -> M -> Y
        A -> Y
        P -> Y
        P -> A
        U -> A
        U -> M
    """)
    # P rules out A, so the remaining set {M} cannot cut M <- U -> A -> Y.
    assert find_frontdoor_adjustment_set(
        dag, interventions="X", outcomes="Y", allowed=("A", "M"),
    ) is None


def test_frontdoor_all_treatments_and_outcomes():
    dag = DAG.from_text("""
        X1 -> X2 -> M2 -> Y2
        X1 -> M1 -> Y1
        U -> X1
        U -> Y1
    """)
    assert find_frontdoor_adjustment_set(
        dag, interventions=("X1", "X2"), outcomes=("Y1", "Y2"), allowed=("M1", "M2"),
    ) == frozenset({"M1", "M2"})
    assert find_frontdoor_adjustment_set(
        dag, interventions=("X1", "X2"), outcomes=("Y1", "Y2"), allowed="M1",
    ) is None


def test_frontdoor_empty_witness_and_absence_are_distinct():
    disconnected = DAG.from_text("U -> X\nU -> Y")
    assert find_frontdoor_adjustment_set(
        disconnected, interventions="X", outcomes="Y", allowed=(),
    ) == frozenset()
    assert frontdoor_adjustment_set_is_valid(
        disconnected, interventions="X", outcomes="Y", adjustment=(),
    )
    graph = DAG.from_text("X -> Y")
    assert find_frontdoor_adjustment_set(graph, interventions="X", outcomes="Y") is None


@pytest.mark.parametrize("query", (
    {"interventions": (), "outcomes": "Y"},
    {"interventions": "X", "outcomes": "X"},
    {"interventions": "X", "outcomes": "Y", "allowed": "Y"},
    {"interventions": "X", "outcomes": "Y", "allowed": (), "required": "M"},
    {"interventions": "X", "outcomes": "Y", "required": "unknown"},
))
def test_frontdoor_rejects_malformed_queries(query):
    graph = DAG.from_text("X -> M -> Y")
    with pytest.raises(FrontdoorAdjustmentDomainError):
        find_frontdoor_adjustment_set(graph, **query)


def test_frontdoor_requires_validated_dag():
    graph = AcyclicDirectedBidirectedGraph.from_text("X <-> Y")
    with pytest.raises(FrontdoorAdjustmentDomainError):
        find_frontdoor_adjustment_set(graph, interventions="X", outcomes="Y")
