import pytest

from causal_graph_algorithms import DAG, GraphValidationError, Mark, m_separated
from causal_graph_algorithms.selection_intervention_twin import (
    interventional_twin_graph,
    project_interventional_twin_graph,
)
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def test_dai_figure_3_clinical_twin_and_figure_4_projected_marks():
    dag = DAG.from_text("X1 -> S; X2 -> S")
    twin = interventional_twin_graph(dag, targets="X1", selection="S")
    basal = dict(twin.basal_copies)["X1"]
    noise = dict(twin.shared_noise)["X1"]

    assert twin.conditioned == ("S",)
    assert set(twin.observed) == {twin.indicator, "X1", "X2"}
    assert twin.graph.topology.directed == {
        (twin.indicator, "X1"), (noise, "X1"), (noise, basal), (basal, "S"), ("X2", "S"),
    }

    projected = project_interventional_twin_graph(twin)
    assert projected.topology.edge("X2", "X1") == (Mark.TAIL, Mark.ARROW)
    assert projected.topology.edge(twin.indicator, "X1") == (Mark.TAIL, Mark.ARROW)
    assert m_separated(projected, twin.indicator, "X2", ())
    assert not m_separated(projected, twin.indicator, "X2", ("X1",))

    baseline = project_interventional_twin_graph(interventional_twin_graph(dag, targets=(), selection="S"))
    assert baseline.topology.edge("X1", "X2") == (Mark.TAIL, Mark.TAIL)


def test_twin_splits_descendants_and_preserves_unaffected_parents():
    graph = DAG.from_text("A -> B; X -> B; B -> S; __intervention -> X")
    twin = interventional_twin_graph(graph, targets="A", selection="S")
    assert twin.indicator != "__intervention"
    basal = dict(twin.basal_copies)
    assert set(basal) == {"A", "B"}
    assert {("X", basal["B"]), (basal["A"], basal["B"]), (basal["B"], "S")} <= twin.graph.topology.directed
    with pytest.raises(SearchBudgetExceeded, match="projected pairs"):
        project_interventional_twin_graph(twin, max_observed_pairs=2)
    with pytest.raises(GraphValidationError, match="selection"):
        interventional_twin_graph(graph, targets="A", selection="B")
