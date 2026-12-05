from fractions import Fraction as Q
from itertools import product

import pytest

from causal_graph_algorithms import DAG
from causal_graph_algorithms.estimators.proximal import (
    ProximalBridgeError,
    proximal_graph_conditions_hold,
    proximal_mean_from_tables,
)


_PROXY_GRAPH = "U --> A; U --> Y; U --> Z; U --> W; A --> Y"
_ROLES = {
    "treatment": "A", "outcome": "Y", "treatment_proxy": "Z",
    "outcome_proxy": "W", "latent_confounders": "U",
}


def test_proximal_graph_checks_baseline_covariates():
    graph = DAG.from_text(_PROXY_GRAPH + "; C --> Z; C --> Y")
    assert proximal_graph_conditions_hold(graph, **_ROLES, covariates="C")
    assert not proximal_graph_conditions_hold(graph, **_ROLES)


@pytest.mark.parametrize("extra_edges", ["Z --> Y", "Z --> W", "L --> A; L --> Y"])
def test_proximal_graph_rejects_open_paths(extra_edges):
    graph = DAG.from_text(f"{_PROXY_GRAPH}; {extra_edges}")
    assert not proximal_graph_conditions_hold(graph, **_ROLES)


def test_proximal_graph_rejects_treatment_descendants_in_baseline():
    graph = DAG.from_text(_PROXY_GRAPH + "; A --> C")
    assert not proximal_graph_conditions_hold(graph, **_ROLES, covariates="C")


@pytest.mark.parametrize("overrides", [
    {"outcome_proxy": "Z"}, {"covariates": "U"}, {"treatment_proxy": "unknown"},
    {"latent_confounders": ()},
])
def test_proximal_graph_rejects_invalid_roles(overrides):
    with pytest.raises(ValueError):
        proximal_graph_conditions_hold(DAG.from_text(_PROXY_GRAPH), **(_ROLES | overrides))


@pytest.mark.parametrize("treatment", [0, 1])
def test_proximal_mean_matches_direct_intervention_in_an_enum_scm(treatment):
    # Uniform independent noise. A, Z, and W are noisy views of U.
    rows = []
    for u, e_a, e_z, e_w in product(range(2), range(4), range(4), range(4)):
        a = int(e_a < 1 + 2 * u)
        z = int(e_z < 1 + u)
        w = int(e_w < 1 + 2 * u)
        rows.append((a, z, w, 2 * a + 3 * u))
    proxy_probabilities = []
    outcome_means = []
    for proxy in (0, 1):
        cells = [(w, y) for a, z, w, y in rows if (a, z) == (treatment, proxy)]
        proxy_probabilities.append(tuple(Q(sum(w == level for w, _ in cells), len(cells))
                                         for level in (0, 1)))
        outcome_means.append(Q(sum(y for _, y in cells), len(cells)))
    proxy_marginal = tuple(Q(sum(w == level for _, _, w, _ in rows), len(rows))
                           for level in (0, 1))
    direct_mean = Q(sum(2 * treatment + 3 * u for u in (0, 1)), 2)
    observed_outcomes = [y for a, _, _, y in rows if a == treatment]
    assert Q(sum(observed_outcomes), len(observed_outcomes)) != direct_mean
    assert proximal_mean_from_tables(proxy_probabilities, outcome_means, proxy_marginal) == direct_mean


def test_nonunique_bridge_can_have_a_unique_mean():
    row = (Q(1, 3), Q(2, 3))
    assert proximal_mean_from_tables((row, row), (7, 7), row) == Q(7)
    with pytest.raises(ProximalBridgeError, match="varies across"):
        proximal_mean_from_tables((row, row), (7, 7), (Q(1, 2), Q(1, 2)))


def test_proximal_mean_rejects_inconsistent_equations():
    with pytest.raises(ProximalBridgeError, match="no solution"):
        proximal_mean_from_tables(((0, 1), (0, 1)), (1, 2), (0, 1))


def test_proximal_mean_accepts_rectangular_consistent_equations():
    assert proximal_mean_from_tables(((0, 1), (1, 0), (Q(1, 3), Q(2, 3))),
                                     (5, -1, 3), (Q(3, 4), Q(1, 4))) == Q(1, 2)


@pytest.mark.parametrize(("probabilities", "means", "marginal"), [
    ((), (), (0, 1)),
    (((1,),), (2,), (0, 1)),
    (((0, 1),), (2, 3), (0, 1)),
    (((Q(1, 2), Q(1, 3)),), (2,), (Q(1, 2), Q(1, 2))),
    (((0.5, 0.5),), (2,), (Q(1, 2), Q(1, 2))),
    (((0, 1),), (True,), (0, 1)),
    (((0, 1),), (2,), (1, 0)),
    (((0, 1),), (2,), (-1, 2)),
])
def test_proximal_mean_validates_exact_supported_tables(probabilities, means, marginal):
    with pytest.raises(ValueError) as error:
        proximal_mean_from_tables(probabilities, means, marginal)
    assert not isinstance(error.value, ProximalBridgeError)
