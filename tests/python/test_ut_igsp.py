import pytest

from causal_graph_algorithms import DAG, GraphValidationError
from causal_graph_algorithms.ut_igsp import infer_intervention_targets, intervention_covered_edges


def test_ut_igsp_target_union_and_i_covered_moves_treat_known_targets_differently():
    graph = DAG.from_text("Z -> X; X -> Y; Z -> Y")

    def invariant(regime, vertex, parents):
        assert parents == {"Z": (), "X": ("Z",), "Y": ("Z", "X")}[vertex]
        return (regime, vertex) not in {(1, "Z"), (1, "Y")}

    targets = (("X",), ())
    assert infer_intervention_targets(graph, invariant, known_targets=targets) == (("X",), ("Z", "Y"))
    # X is known targeted only in regime 0, where Y is invariant. Z's
    # estimated target status in regime 1 does not restrict Z -> X.
    assert intervention_covered_edges(graph, invariant, known_targets=targets) == (("Z", "X"),)

    def changed_y(regime, vertex, parents):
        return (regime, vertex) != (0, "Y")

    assert intervention_covered_edges(graph, changed_y, known_targets=targets) == (("Z", "X"), ("X", "Y"))


def test_ut_igsp_requires_boolean_invariance_and_declared_target_labels():
    graph = DAG.from_text("X -> Y")
    with pytest.raises(GraphValidationError, match="boolean"):
        infer_intervention_targets(graph, lambda *_: None, known_targets=((),))
    with pytest.raises(GraphValidationError, match="unknown vertex"):
        intervention_covered_edges(graph, lambda *_: True, known_targets=(("missing",),))
