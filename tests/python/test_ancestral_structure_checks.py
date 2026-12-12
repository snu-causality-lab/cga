import pytest

from causal_graph_algorithms import ClosedPAG, DAG, Mark, MaximalAncestralGraph
from causal_graph_algorithms.ancestral_structure_checks import (
    constrain_mag_ancestry,
    find_removability_violation,
)
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def test_directional_path_constraints_retain_the_common_marks():
    pag = ClosedPAG.from_mag(MaximalAncestralGraph.from_text("X -> M; M -> Y"))
    result = constrain_mag_ancestry(pag, required_paths=(("X", "Y"),))
    assert result is not None
    assert result.member_count == 1
    assert result.consensus.edge("X", "M") == (Mark.TAIL, Mark.ARROW)
    assert result.consensus.edge("M", "Y") == (Mark.TAIL, Mark.ARROW)
    assert constrain_mag_ancestry(
        pag, required_paths=(("X", "Y"),), forbidden_paths=(("M", "Y"),),
    ) is None


def test_path_priors_use_the_directed_mixed_class_without_selection_edges():
    pag = ClosedPAG.from_mag(MaximalAncestralGraph.from_text("X <-> Y"))
    result = constrain_mag_ancestry(pag, forbidden_paths=(("X", "Y"), ("Y", "X")))
    assert result is not None
    assert result.member_count == 1
    assert result.consensus.edge("X", "Y") == (Mark.ARROW, Mark.ARROW)


def test_removability_returns_the_ci_lost_by_vertex_removal():
    graph = DAG.from_text("A -> M; M -> B")
    assert find_removability_violation(graph, "A") is None
    witness = find_removability_violation(graph, "M")
    assert witness is not None
    assert witness.statement.left | witness.statement.right == {"A", "B"}
    assert witness.statement.given == frozenset()
    assert witness.originally_separated is False
    assert witness.induced_separated is True
    with pytest.raises(SearchBudgetExceeded):
        find_removability_violation(graph, "M", max_queries=0)


def test_a_pure_bidirected_collider_is_removable_in_a_three_vertex_mag():
    graph = MaximalAncestralGraph.from_text("A <-> M; M <-> B")
    assert find_removability_violation(graph, "M") is None
