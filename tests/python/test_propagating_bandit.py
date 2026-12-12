from fractions import Fraction

import pytest

from causal_graph_algorithms import DAG
from causal_graph_algorithms.propagating_bandit import (
    propagating_bandit_design_score,
    propagating_bandit_probabilities,
)
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def test_fixed_binary_laws_propagate_reward_and_parent_exposure():
    graph = DAG.from_text("A -> B -> Y")
    cpts = {
        "A": {(): Fraction(1, 4)},
        "B": {(0,): Fraction(1, 3), (1,): Fraction(2, 3)},
        "Y": {(0,): 0, (1,): 1},
    }
    result = propagating_bandit_probabilities(graph, cpts, reward="Y", interventions=({}, {"A": 1}, {"B": 0}))
    assert result.reward_probabilities == (Fraction(5, 12), Fraction(2, 3), 0)
    contexts = {(row.node, row.parent_bits): row.exposure_probabilities for row in result.contexts}
    assert contexts["A", ()] == (1, 0, 1)
    assert contexts["B", (0,)] == (Fraction(3, 4), 0, 0)
    assert contexts["B", (1,)] == (Fraction(1, 4), 1, 0)
    assert contexts["Y", (1,)] == (Fraction(5, 12), Fraction(2, 3), 0)
    assert contexts["Y", (0,)] == (Fraction(7, 12), Fraction(1, 3), 1)


def test_design_objective_uses_the_paper_s_offset_for_a_fixed_mixture():
    graph = DAG.from_text("Y")
    probabilities = propagating_bandit_probabilities(
        graph, {"Y": {(): Fraction(1, 2)}}, reward="Y", interventions=({}, {"Y": 0}),
    )
    assert propagating_bandit_design_score(probabilities, mixture=(Fraction(1, 2), Fraction(1, 2))) == Fraction(2, 3)
    assert propagating_bandit_design_score(probabilities, mixture=(0, 1)) == 1
    with pytest.raises(ValueError, match="sum to one"):
        propagating_bandit_design_score(probabilities, mixture=(0, 0))
    with pytest.raises(SearchBudgetExceeded):
        propagating_bandit_probabilities(graph, {"Y": {(): 1}}, reward="Y", interventions=({},), max_assignments=1)
