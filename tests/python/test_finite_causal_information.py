from fractions import Fraction
from math import log

import pytest

from causal_graph_algorithms import DAG, DirectedBidirectedGraph
from causal_graph_algorithms.finite_causal_information import (
    causal_entropy_score,
    multifidelity_information_score,
)


def test_causal_entropy_scores_the_joint_target_even_when_the_graph_is_fixed():
    graph = DAG.from_text("X -> Y")
    posterior = {(graph, "low"): Fraction(1, 2), (graph, "high"): Fraction(1, 2)}
    likelihoods = {(graph, "low"): {"b": 1}, (graph, "high"): {"a": 1}}
    score = causal_entropy_score(posterior, likelihoods, cost=2)
    assert score.information_gain == pytest.approx(log(2))
    assert score.information_per_cost == pytest.approx(log(2) / 2)
    with pytest.raises(ValueError, match="positive"):
        causal_entropy_score(posterior, likelihoods, cost=0)
    with pytest.raises(ValueError, match="sum to one"):
        causal_entropy_score(posterior, {(graph, "low"): {"a": 0}, (graph, "high"): {"a": 1}})
    with pytest.raises(ValueError, match="floating-point range"):
        causal_entropy_score(posterior, likelihoods, cost=Fraction(1, 10**310))


def test_graph_posterior_marginalizes_different_node_orders_of_the_same_structure():
    first = DAG.from_graph(DirectedBidirectedGraph(nodes=("X", "Y"), directed=(("X", "Y"),)))
    second = DAG.from_graph(DirectedBidirectedGraph(nodes=("Y", "X"), directed=(("X", "Y"),)))
    posterior = {(first, "same"): Fraction(1, 2), (second, "same"): Fraction(1, 2)}
    likelihoods = {(first, "same"): {"a": 1}, (second, "same"): {"b": 1}}
    assert causal_entropy_score(posterior, likelihoods).information_gain == 0


def test_fidelity_criterion_marginalizes_nuisance_oracle_scm_before_information():
    laws = {"l0": {"z0": 1}, "l1": {"z1": 1}}
    independent = {(l, h): Fraction(1, 4) for l in laws for h in ("h0", "h1")}
    assert multifidelity_information_score(independent, fidelity=0, likelihoods=laws, cost=1).information_gain == 0
    joint = {("l0", "h0"): Fraction(1, 2), ("l0", "h1"): Fraction(1, 4), ("l1", "h1"): Fraction(1, 4)}
    expected = 0.5 * log(Fraction(4, 3)) + 0.25 * log(Fraction(2, 3)) + 0.25 * log(2)
    scored = multifidelity_information_score(joint, fidelity=0, likelihoods=laws, cost=2)
    assert scored.information_gain == pytest.approx(expected)
    assert scored.information_per_cost == pytest.approx(expected / 2)
    with pytest.raises(ValueError, match="fidelity"):
        multifidelity_information_score(joint, fidelity=2, likelihoods=laws, cost=1)
