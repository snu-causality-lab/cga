from fractions import Fraction

import pytest

from causal_graph_algorithms import GraphValidationError
from causal_graph_algorithms.matching_intervention import MatchingInterventionState
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def test_matching_feedback_partitions_the_three_cycle_support():
    state = MatchingInterventionState.from_support(
        ("r1", "r2", "r3"), {"A": ("r1", "r3"), "B": ("r1", "r2"), "C": ("r2", "r3")},
    )
    assert state.matching_count == 2
    assert state.expected_eliminations("A") == 1
    assert state.choose_intervention() == "A"
    assert tuple((x.row, x.matching_count) for x in state.outcomes("A")) == (("r1", 1), ("r3", 1))
    next_state = state.observe("A", "r3")
    assert next_state.matching_count == 1
    assert next_state.choose_intervention() is None
    assert tuple((x.row, x.matching_count) for x in next_state.outcomes("B")) == (("r1", 1),)
    with pytest.raises(GraphValidationError):
        next_state.observe("B", "r2")


def test_matching_support_detects_hall_failure_and_budget_exhaustion():
    with pytest.raises(GraphValidationError, match="perfect matching"):
        MatchingInterventionState.from_support(("r1", "r2"), {"A": ("r1",), "B": ("r1",)})
    with pytest.raises(SearchBudgetExceeded):
        MatchingInterventionState.from_support(
            ("r1", "r2"), {"A": ("r1", "r2"), "B": ("r1", "r2")}, max_states=2,
        )


def test_matching_state_handles_diagonal_only_support():
    state = MatchingInterventionState.from_support(("r1", "r2"), {"A": "r1", "B": "r2"})
    assert state.matching_count == 1
    assert state.expected_eliminations("B") == 0
    assert state.choose_intervention() is None


def test_uniform_prior_weights_each_matching_rather_than_each_outcome():
    state = MatchingInterventionState.from_support(
        ("r1", "r2", "r3"), {"A": ("r1", "r2"), "B": ("r1", "r2"), "C": ("r2", "r3")},
    )
    assert state.matching_count == 2
    assert state.expected_eliminations("C") == 0
    asymmetric = MatchingInterventionState.from_support(
        ("r1", "r2", "r3"), {"A": ("r1", "r2", "r3"), "B": ("r1", "r2"), "C": ("r2", "r3")},
    )
    assert asymmetric.matching_count == 3
    assert asymmetric.expected_eliminations("B") == Fraction(4, 3)
    assert asymmetric.expected_eliminations("A") == 2
