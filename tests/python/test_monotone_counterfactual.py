"""Maiti et al. (2025), Lemma 2 on binary ordered responses."""

from fractions import Fraction
from itertools import product

import pytest

from causal_graph_algorithms.monotone_counterfactual import (
    MonotoneResponseTerm,
    reduce_monotone_binary_pair,
)


def test_binary_reduction_matches_direct_joint_mass_for_both_differences():
    # All increasing response types plus a separate event with varied mass.
    law = (
        (False, False, True, Fraction(1, 8)),
        (False, True, True, Fraction(2, 8)),
        (True, True, True, Fraction(1, 8)),
        (False, True, False, Fraction(4, 8)),
    )
    for lower, upper, difference in product((False, True), repeat=3):
        terms = reduce_monotone_binary_pair(lower, upper, difference_value=difference)
        direct = sum(p for l, u, event, p in law if event and (l, u) == (lower, upper))
        reconstructed = sum(
            term.coefficient * sum(
                p for l, u, event, p in law
                if event and (l if term.assignment == "lower" else u) == term.response
            )
            for term in terms
        )
        assert reconstructed == direct


def test_both_source_forms_and_impossible_pair():
    assert reduce_monotone_binary_pair(False, True) == (
        MonotoneResponseTerm(1, "upper", True),
        MonotoneResponseTerm(-1, "lower", True),
    )
    assert reduce_monotone_binary_pair(False, True, difference_value=False) == (
        MonotoneResponseTerm(1, "lower", False),
        MonotoneResponseTerm(-1, "upper", False),
    )
    assert reduce_monotone_binary_pair(True, False) == ()


def test_reduction_rejects_nonbinary_assignment():
    with pytest.raises(ValueError, match="booleans"):
        reduce_monotone_binary_pair(0, True)  # type: ignore[arg-type]
