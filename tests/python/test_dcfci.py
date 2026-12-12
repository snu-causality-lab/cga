import pytest

from causal_graph_algorithms.conditional_independence import CIDomainError, CIStatement
from causal_graph_algorithms.dcfci import rank_dc_fci_candidates, score_dc_fci_pag
from causal_graph_algorithms.maximality import MaximalAncestralGraph
from causal_graph_algorithms.pag import ClosedPAG
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def _mag(text: str) -> MaximalAncestralGraph:
    return MaximalAncestralGraph.from_text(text)


def test_definition_two_for_figure_one_true_pag() -> None:
    # Ribeiro and Heider (2026), Figure 1(a,b). The 24 independence
    # probabilities are from Table VIII in the authors' arXiv v1 supplement.
    # https://doi.org/10.1109/TPAMI.2026.3694088
    # https://arxiv.org/html/2505.06542v1#A13.T8
    mag = _mag("X -> A; A <-> B; A -> Y; B -> Y")
    posteriors = {
        CIStatement(left, right, given): probability
        for (left, right), rows in {
            ("A", "B"): [((), 1.78e-12), ("X", 1.87e-13), ("Y", 0), (("X", "Y"), 0)],
            ("A", "X"): [((), 0), ("B", 0), ("Y", 0), (("B", "Y"), 0)],
            ("A", "Y"): [((), 0.0366), ("B", 3.02e-12), ("X", 0.198), (("B", "X"), 5.57e-10)],
            ("B", "X"): [((), 0.672), ("A", 0.185), ("Y", 0.204), (("A", "Y"), 0.368)],
            ("B", "Y"): [((), 0), ("A", 0), ("X", 0), (("A", "X"), 0)],
            ("X", "Y"): [((), 0.105), ("A", 0.388), ("B", 0.0136), (("A", "B"), 0.683)],
        }.items()
        for given, probability in rows
    }
    score = score_dc_fci_pag(ClosedPAG.from_mag(mag), posteriors)
    assert score == score_dc_fci_pag(mag, posteriors)
    assert score.hypothesis_count == 24
    assert (score.lower, score.upper) == pytest.approx((0, 0.612))
    assert score.point is None


def test_figure_two_candidate_list_scores_at_depths_zero_one_and_two() -> None:
    # Accepted TPAMI Example 1 labels and probabilities. These are complete
    # MAG representatives of the compared graphs, evaluated only on the
    # relations used for the comparison at the corresponding depth.
    complete = _mag("X -> A; X -> B; X -> Y; A -> B; A -> Y; B -> Y")
    base = _mag("X -> A; X -> Y; B -> A; B -> Y; A -> Y")
    separated_x_y = _mag("X -> A; A <-> B; B <-> Y; A -> Y")
    separated_a_y = _mag("X -> A; X -> Y; A <-> B; B <-> Y")
    truth = _mag("X -> A; A <-> B; A -> Y; B -> Y")
    bx = CIStatement("B", "X")
    xy_a = CIStatement("X", "Y", "A")
    ay_x = CIStatement("A", "Y", "X")
    xy_ab = CIStatement("X", "Y", ("A", "B"))
    probabilities = {bx: 0.671, xy_a: 0.388, ay_x: 0.198, xy_ab: 0.683}
    comparisons = (
        ({"a": complete, "b": base}, (bx,), [("b", 0.671, 0.671), ("a", 0.329, 0.329)]),
        ({"d": separated_x_y, "e": separated_a_y, "c": base}, (bx, xy_a, ay_x),
         [("c", 0.414, 0.612), ("d", 0.19, 0.388), ("e", 0.0, 0.198)]),
        ({"g": base, "h": truth}, (bx, xy_ab), [("h", 0.683, 0.683), ("g", 0.317, 0.317)]),
    )
    for candidates, relations, expected in comparisons:
        ranking = rank_dc_fci_candidates(
            {name: ClosedPAG.from_mag(graph) for name, graph in candidates.items()},
            probabilities,
            relevant_statements=relations,
        )
        for (name, score), (label, lower, upper) in zip(ranking, expected, strict=True):
            assert name == label
            # The displayed marginals 0.612 and 0.802 give 0.414; the
            # accepted manuscript reports a lower bound of 0.413.
            assert (score.lower, score.upper) == pytest.approx((lower, upper))
            if lower == upper:
                assert score.point == pytest.approx(lower)


def test_point_scores_and_complement_use_supplied_probability_only() -> None:
    mag = _mag("A -> B; C")
    posteriors = {
        CIStatement("A", "B"): 0,
        CIStatement("A", "C"): 1,
        CIStatement("B", "C"): 1e-120,
    }
    score = score_dc_fci_pag(mag, posteriors, max_conditioning_size=0, max_queries=3)
    assert (score.lower, score.upper, score.point) == (1e-120, 1e-120, 1e-120)
    singleton = score_dc_fci_pag(_mag("A"), {}, max_queries=0)
    assert (singleton.point, singleton.hypothesis_count) == (1.0, 0)


@pytest.mark.parametrize("probability", [True, "0.8", float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_posterior_is_rejected(probability: float) -> None:
    with pytest.raises(CIDomainError, match="posterior"):
        score_dc_fci_pag(_mag("A -> B"), {CIStatement("A", "B"): probability})


def test_missing_evidence_and_budget_fail_closed() -> None:
    graph = _mag("A -> B; C")
    partial = {CIStatement("A", "B"): 0.2}
    with pytest.raises(CIDomainError, match="missing posterior"):
        score_dc_fci_pag(graph, partial)
    with pytest.raises(SearchBudgetExceeded, match="max_queries=5"):
        score_dc_fci_pag(graph, partial, max_queries=5)
    with pytest.raises(CIDomainError, match="scope"):
        score_dc_fci_pag(graph, {CIStatement("A", "D"): 0.5})
    with pytest.raises(CIDomainError, match="pairwise"):
        score_dc_fci_pag(graph, {CIStatement(("A", "B"), "C"): 0.5})


def test_relative_comparison_omits_common_hypotheses_and_preserves_ties() -> None:
    connected = _mag("A -> B; C")
    reversed_edge = _mag("B -> A; C")
    disconnected = _mag("B; A; C")
    disputed = CIStatement("A", "B")
    common = CIStatement("A", "C")
    ranking = rank_dc_fci_candidates(
        {"second": connected, "first": disconnected, "third": reversed_edge},
        {disputed: 0.5},
        relevant_statements=(common, disputed, CIStatement("B", "A")),
    )
    assert [name for name, _ in ranking] == ["second", "first", "third"]
    assert all(score.point == 0.5 and score.hypothesis_count == 1 for _, score in ranking)
    agreed = rank_dc_fci_candidates({"one": connected, "two": reversed_edge}, {disputed: 0.19})
    assert all(score.point == 1.0 and score.hypothesis_count == 0 for _, score in agreed)
    with pytest.raises(CIDomainError, match="same vertices"):
        rank_dc_fci_candidates({"scope 1": connected, "scope 2": _mag("A -> B")}, {disputed: 0.5})
