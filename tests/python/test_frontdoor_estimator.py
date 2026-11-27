from itertools import product
from math import ulp
from sys import float_info

import pytest

from causal_graph_algorithms.estimators import FrontdoorSupportError, estimate_frontdoor_mean


@pytest.mark.parametrize(("intervention", "expected"), [(0, 1.75), (1, 3.25)])
def test_frontdoor_mean_matches_direct_intervention_in_a_confounded_scm(intervention, expected):
    # U confounds A and Y. Independent E_A and E_M are uniform on {0, 1, 2, 3}.
    data = {"A": [], "M": [], "Y": []}
    for u, e_a, e_m in product(range(2), range(4), range(4)):
        a = int(e_a < 1 + 2 * u)
        m = int(e_m < 1 + 2 * a)
        data["A"].append(a)
        data["M"].append(m)
        data["Y"].append(3 * m + 2 * u)

    # Replace the treatment equation with A = a and average over U and E_M.
    direct = sum(3 * (e_m < 1 + 2 * intervention) + 2 * u
                 for u, e_m in product(range(2), range(4))) / 8
    assert direct == expected
    observed_outcomes = [y for a, y in zip(data["A"], data["Y"]) if a == intervention]
    assert sum(observed_outcomes) / len(observed_outcomes) != expected

    assert estimate_frontdoor_mean(
        data, treatment="A", mediators="M", outcome="Y", intervention=intervention,
    ) == pytest.approx(direct)


def test_frontdoor_mean_uses_joint_mediator_profiles():
    profiles = (
        ((0, 0), (0, 0), (0, 1), (1, 0), (1, 1), (1, 1)),
        ((0, 0), (0, 1), (0, 1), (1, 0), (1, 0), (1, 1)),
    )
    data = {"A": [], "M1": [], "M2": [], "Y": []}
    for u, e_a, e_m in product(range(2), range(4), range(6)):
        a = int(e_a < 1 + 2 * u)
        m1, m2 = profiles[a][e_m]
        data["A"].append(a)
        data["M1"].append(m1)
        data["M2"].append(m2)
        data["Y"].append(6 * m1 * m2 + 2 * u)

    # The mediator marginals are the same in both arms. The joint law changes.
    for intervention, expected in enumerate((3.0, 2.0)):
        direct = sum(6 * m1 * m2 + 2 * u
                     for u, (m1, m2) in product(range(2), profiles[intervention])) / 12
        assert direct == expected
        assert estimate_frontdoor_mean(
            data, treatment="A", mediators=("M1", "M2"), outcome="Y",
            intervention=intervention,
        ) == pytest.approx(direct)


def test_frontdoor_support_only_requires_mediator_states_in_the_target_arm():
    data = {"A": ("control", "control", "treated"), "M": (0, 1, 0), "Y": (2, 4, 6)}
    roles = {"treatment": "A", "mediators": "M", "outcome": "Y"}
    assert estimate_frontdoor_mean(data, **roles, intervention="treated") == pytest.approx(10 / 3)
    with pytest.raises(FrontdoorSupportError, match="no outcomes.*'treated'"):
        estimate_frontdoor_mean(data, **roles, intervention="control")
    with pytest.raises(FrontdoorSupportError, match="'unknown'.*not observed"):
        estimate_frontdoor_mean(data, **roles, intervention="unknown")


@pytest.mark.parametrize("outcome", [float_info.max, ulp(0.0)])
def test_constant_frontdoor_outcome_is_preserved_at_float_limits(outcome):
    data = {"A": (0,) + (1,) * 6 + (2,) * 6, "M": (0,) * 13, "Y": (outcome,) * 13}
    assert estimate_frontdoor_mean(
        data, treatment="A", mediators="M", outcome="Y", intervention=0,
    ) == outcome


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"A": (), "M": (), "Y": ()}, "at least one row"),
        ({"A": (0,), "M": (0, 1), "Y": (1,)}, "longer"),
        ({"A": (0,), "M": (0,)}, "missing column 'Y'"),
        ({"A": (0,), "M": (None,), "Y": (1,)}, "column 'M'.*finite"),
        ({"A": (float("nan"),), "M": (0,), "Y": (1,)}, "column 'A'.*finite"),
        ({"A": (0,), "M": (0,), "Y": (float("inf"),)}, "column 'Y'.*finite"),
        ({"A": (0,), "M": (0,), "Y": ("1",)}, "column 'Y'.*finite"),
    ],
)
def test_frontdoor_rejects_invalid_columns(data, message):
    with pytest.raises(ValueError, match=message):
        estimate_frontdoor_mean(data, treatment="A", mediators="M", outcome="Y", intervention=0)


@pytest.mark.parametrize("mediators", [(), ("A",), ("M", "M"), ("Y",)])
def test_frontdoor_requires_distinct_columns_and_at_least_one_mediator(mediators):
    with pytest.raises(ValueError, match="distinct columns.*at least one mediator"):
        estimate_frontdoor_mean(
            {"A": (0,), "M": (0,), "Y": (1,)},
            treatment="A", mediators=mediators, outcome="Y", intervention=0,
        )
