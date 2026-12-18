from fractions import Fraction

import pytest

from causal_graph_algorithms.context_selected_g_formula import context_selected_g_formula
from causal_graph_algorithms.directed_bidirected import DAG
from causal_graph_algorithms.errors import IdentificationDomainError


def test_theorem_two_with_laidback_and_parent_support() -> None:
    graph = DAG.from_text("W -> S\nW -> Y\nS -> Y")
    states = {"W": ("0", "1"), "Y": ("0", "1")}
    laidback, serious = frozenset(), frozenset({"Y"})
    observations = {
        (laidback, ("0", "0")): Fraction(3, 16),
        (laidback, ("0", "1")): Fraction(1, 16),
        (laidback, ("1", "0")): Fraction(1, 16),
        (laidback, ("1", "1")): Fraction(3, 16),
        (serious, ("0", "0")): Fraction(1, 4),
        (serious, ("1", "0")): Fraction(1, 4),
    }
    result = context_selected_g_formula(
        graph, selector="S", state_spaces=states, observed=observations, outcomes={"Y": "1"},
    )
    assert result == Fraction(1, 2)
    intervened = context_selected_g_formula(
        graph, selector="S", state_spaces=states, observed=observations,
        outcomes={"Y": "1"}, interventions={"W": "1"},
    )
    assert intervened == Fraction(3, 4)


def test_marginal_selector_support_does_not_cover_the_parent_assignment() -> None:
    graph = DAG.from_text("W -> S\nW -> Y\nS -> Y")
    states = {"W": ("0", "1"), "Y": ("0", "1")}
    laidback, serious = frozenset(), frozenset({"Y"})
    observations = {
        (laidback, ("0", "0")): Fraction(1, 4),
        (laidback, ("0", "1")): Fraction(1, 4),
        (serious, ("1", "0")): Fraction(1, 4),
        (serious, ("1", "1")): Fraction(1, 4),
    }
    with pytest.raises(IdentificationDomainError, match="laidback parent support"):
        context_selected_g_formula(
            graph, selector="S", state_spaces=states, observed=observations,
            outcomes={"Y": "1"},
        )


def test_factors_may_use_different_laidback_contexts() -> None:
    graph = DAG.from_text("W -> Y\nS -> W\nS -> Y")
    states = {"W": ("0", "1"), "Y": ("0", "1")}
    y_target, w_target = frozenset({"Y"}), frozenset({"W"})
    observations = {
        (y_target, ("0", "0")): Fraction(1, 8),
        (y_target, ("1", "0")): Fraction(3, 8),
        (w_target, ("0", "0")): Fraction(1, 4),
        (w_target, ("1", "1")): Fraction(1, 4),
    }
    result = context_selected_g_formula(
        graph, selector="S", state_spaces=states, observed=observations, outcomes={"Y": "1"},
    )
    assert result == Fraction(3, 4)
