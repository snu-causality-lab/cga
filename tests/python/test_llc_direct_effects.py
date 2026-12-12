from fractions import Fraction

import pytest

from causal_graph_algorithms.errors import GraphValidationError
from causal_graph_algorithms.llc_direct_effects import LLCExperiment, solve_llc_direct_effects


def test_llc_separates_experimental_and_direct_effects_in_a_cycle():
    # Independently calculate each single-target effect by substituting the
    # intervened variable into the remaining equations.
    experiments = (
        LLCExperiment(("A",), {("A", "B"): Fraction(1, 2), ("A", "C"): Fraction(21, 40)}),
        LLCExperiment(("B",), {("B", "A"): Fraction(1, 3), ("B", "C"): Fraction(23, 60)}),
        LLCExperiment(("C",), {("C", "A"): 0, ("C", "B"): 0}),
    )
    result = solve_llc_direct_effects(("A", "B", "C"), experiments)
    assert {(src, dst): value for src, dst, value in result.coefficients} == {
        ("A", "B"): Fraction(1, 2), ("A", "C"): Fraction(2, 5),
        ("B", "A"): Fraction(1, 3), ("B", "C"): Fraction(1, 4),
        ("C", "A"): 0, ("C", "B"): 0,
    }
    assert result.unresolved == ()


def test_llc_reports_individual_fixed_coordinates_below_full_rank():
    result = solve_llc_direct_effects(
        ("A", "B", "C"), (LLCExperiment(("A",), {("A", "B"): 2, ("A", "C"): 0}),),
    )
    assert result.coefficients == (("A", "B", 2),)
    assert set(result.unresolved) == {("A", "C"), ("B", "A"), ("B", "C"), ("C", "A"), ("C", "B")}


def test_llc_rejects_incomplete_and_inconsistent_experimental_effects():
    with pytest.raises(GraphValidationError, match="exactly"):
        solve_llc_direct_effects(("A", "B", "C"), (LLCExperiment(("A",), {("A", "B"): 1}),))
    with pytest.raises(GraphValidationError, match="inconsistent"):
        solve_llc_direct_effects(
            ("A", "B"),
            (LLCExperiment(("A",), {("A", "B"): 1}), LLCExperiment(("A",), {("A", "B"): 2})),
        )
