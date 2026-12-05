from fractions import Fraction
from itertools import combinations_with_replacement, product

import pytest

from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, DAG
from causal_graph_algorithms.estimators.iv import (
    IncompatibleBinaryIVLawError,
    binary_iv_ate_bounds,
    linear_iv_sufficient_condition,
)


def test_conditional_iv_in_a_bow_graph():
    graph = AcyclicDirectedBidirectedGraph.from_text(
        "W --> Z --> A --> M --> Y; W --> Y; A <-> Y"
    )
    assert linear_iv_sufficient_condition(
        graph, instrument="Z", treatment="A", outcome="Y", controls="W",
    )
    assert not linear_iv_sufficient_condition(graph, instrument="Z", treatment="A", outcome="Y")
    assert not linear_iv_sufficient_condition(
        graph, instrument="Z", treatment="A", outcome="Y", controls=("W", "M"),
    )


@pytest.mark.parametrize(
    "text",
    [
        "U --> Z; U --> Y; Z --> A --> Y",
        "Z --> Y; Z --> A --> Y",
        "A --> Z; A --> Y",
        "Z; A --> Y",
    ],
)
def test_linear_iv_rejects_failed_sufficient_conditions(text):
    graph = DAG.from_text(text)
    assert not linear_iv_sufficient_condition(graph, instrument="Z", treatment="A", outcome="Y")


def test_conditioning_can_open_an_instrument_outcome_path():
    # W is a descendant of the instrument and conditioning on it opens
    # Z -> W <- C -> Y. It still has to be blocked after the edge deletion.
    graph = DAG.from_text("Z --> A --> Y; Z --> W; C --> W; C --> Y")
    assert not linear_iv_sufficient_condition(
        graph, instrument="Z", treatment="A", outcome="Y", controls="W",
    )
    assert linear_iv_sufficient_condition(graph, instrument="Z", treatment="A", outcome="Y")


def test_conditional_iv_targets_the_total_effect_in_a_linear_scm():
    graph = DAG.from_text("W --> Z --> A --> M --> Y; W --> Y; U --> A; U --> Y")
    assert linear_iv_sufficient_condition(
        graph, instrument="Z", treatment="A", outcome="Y", controls="W",
    )
    z_times_a = z_times_y = 0
    for w, u, z_error in product((-1, 1), repeat=3):
        z = w + z_error
        a = z + u
        mediator = 2 * a
        y = 3 * mediator + u + w
        # Residualizing Z on W gives its independent unit-variance error.
        z_times_a += z_error * a
        z_times_y += z_error * y
        # Under do(A=a+1), the outcome increases by 3 * 2 = 6.
    assert Fraction(z_times_y, z_times_a) == 6


def test_iv_roles_must_be_disjoint_known_vertices():
    graph = DAG.from_text("Z --> A --> Y")
    with pytest.raises(ValueError, match="distinct"):
        linear_iv_sufficient_condition(graph, instrument="Z", treatment="A", outcome="A")
    with pytest.raises(ValueError, match="disjoint"):
        linear_iv_sufficient_condition(
            graph, instrument="Z", treatment="A", outcome="Y", controls="Z",
        )
    with pytest.raises(ValueError, match="unknown vertex"):
        linear_iv_sufficient_condition(graph, instrument="U", treatment="A", outcome="Y")


def test_binary_iv_bounds_use_the_treatment_outcome_cell_order():
    # Perfect compliance with different outcome rates in the two arms.
    given_zero = ((Fraction(3, 4), Fraction(1, 4)), (0, 0))
    given_one = ((0, 0), (Fraction(1, 4), Fraction(3, 4)))
    assert binary_iv_ate_bounds(given_zero, given_one) == (Fraction(1, 2), Fraction(1, 2))


def test_balke_pearl_table_one_reproduces_the_reported_bounds():
    given_zero = ((Fraction(74, 11588), Fraction(11514, 11588)), (0, 0))
    given_one = (
        (Fraction(34, 12094), Fraction(2385, 12094)),
        (Fraction(12, 12094), Fraction(9663, 12094)),
    )
    lower, upper = binary_iv_ate_bounds(given_zero, given_one)
    assert (round(lower, 4), round(upper, 4)) == (Fraction(-1946, 10000), Fraction(54, 10000))


def test_binary_iv_bounds_match_an_independent_bounded_response_type_oracle():
    # Each type is (A(0), A(1), Y(0), Y(1)). The LP constraints are the
    # incidence matrix of a bipartite graph, so integer arm counts admit
    # integral optimal type counts. Three equal masses cover this grid.
    size = 3
    expected = {}
    for population in combinations_with_replacement(tuple(product(range(2), repeat=4)), size):
        counts = [0] * 8
        effect = 0
        for a0, a1, y0, y1 in population:
            outcomes = (y0, y1)
            counts[2 * a0 + outcomes[a0]] += 1
            counts[4 + 2 * a1 + outcomes[a1]] += 1
            effect += y1 - y0
        key = tuple(counts)
        lo, hi = expected.get(key, (effect, effect))
        expected[key] = min(lo, effect), max(hi, effect)

    laws = [allocation for allocation in product(range(size + 1), repeat=4) if sum(allocation) == size]
    for first, second in product(laws, repeat=2):
        zero = tuple(tuple(Fraction(x, size) for x in first[i:i+2]) for i in (0, 2))
        one = tuple(tuple(Fraction(x, size) for x in second[i:i+2]) for i in (0, 2))
        targets = expected.get(first + second)
        if targets is None:
            with pytest.raises(IncompatibleBinaryIVLawError):
                binary_iv_ate_bounds(zero, one)
        else:
            lo, hi = targets
            assert binary_iv_ate_bounds(zero, one) == (Fraction(lo, size), Fraction(hi, size))


@pytest.mark.parametrize("bad", [((0, 1),), ((-1, 2), (0, 0)), ((0, 0), (0, 0)), ((0.0, 1), (0, 0))])
def test_binary_iv_bounds_require_exact_normalized_conditional_laws(bad):
    with pytest.raises(ValueError) as error:
        binary_iv_ate_bounds(bad, ((1, 0), (0, 0)))
    assert not isinstance(error.value, IncompatibleBinaryIVLawError)
