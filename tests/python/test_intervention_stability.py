from fractions import Fraction

import pytest

from causal_graph_algorithms import DAG, GraphValidationError
from causal_graph_algorithms.intervention_stability import intervention_stability
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def test_intervention_stability_for_intervened_parent_and_child():
    graph = DAG.from_text("P -> Y; Y -> C; C -> D")
    result = intervention_stability(graph, "Y", regimes=(("P",), ("C",)))
    assert result.stable_sets == (("P",),)
    assert result.ratios == (("P", Fraction(1)), ("C", Fraction(0)), ("D", Fraction(0)))
    assert result.ratio_candidates == ("P",)
    downstream = intervention_stability(graph, "Y", regimes=(("C",),))
    assert downstream.stable_sets == ((), ("P",))
    assert dict(downstream.ratios)["P"] == Fraction(1, 2)
    assert downstream.ratio_candidates == ("P",)


def test_intervention_stability_distinguishes_baseline_and_invalid_inputs():
    graph = DAG.from_text("P -> Y")
    assert intervention_stability(graph, "Y", regimes=((),)).stable_sets == ((), ("P",))
    with pytest.raises(GraphValidationError):
        intervention_stability(graph, "Y", regimes=(("Y",),))
    with pytest.raises(SearchBudgetExceeded):
        intervention_stability(graph, "Y", regimes=((),), max_subsets=1)
