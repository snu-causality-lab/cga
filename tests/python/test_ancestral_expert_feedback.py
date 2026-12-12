from fractions import Fraction
from math import log

import pytest

from causal_graph_algorithms import AncestralGraph, MaximalAncestralGraph
from causal_graph_algorithms.ancestral_expert_feedback import (
    AncestralExpertDomainError,
    AncestralExpertFeedback,
    AncestralRelation,
    ancestral_relation_posterior,
    pool_ancestral_relation_probabilities,
    rank_ancestral_expert_queries,
    update_ancestral_graph_weights,
)


NONE = AncestralRelation.NONE
FORWARD = AncestralRelation.FORWARD
REVERSE = AncestralRelation.REVERSE
BIDIRECTED = AncestralRelation.BIDIRECTED


def test_four_state_likelihood_reweights_a_finite_graph_prior():
    # One correct response has likelihood 7/10. Each of the three
    # alternatives has likelihood 1/10 (da Silva et al., Eq. 4).
    candidates = (
        MaximalAncestralGraph.from_text("A --> B"),
        AncestralGraph.from_text("A <-- B"),
        AncestralGraph.from_text("A <-> B"),
        AncestralGraph.from_text("A; B"),
    )
    weights = (1, 2, 3, 4)
    expected = (Fraction(7, 16), Fraction(2, 16), Fraction(3, 16), Fraction(4, 16))
    assert update_ancestral_graph_weights(
        candidates, weights, (AncestralExpertFeedback(("A", "B"), FORWARD, 0.7),),
    ) == pytest.approx(expected)
    assert update_ancestral_graph_weights(
        candidates, weights, (AncestralExpertFeedback(("B", "A"), REVERSE, 0.7),),
    ) == pytest.approx(expected)


def test_posterior_matches_products_for_distinct_expert_accuracies():
    candidates = (
        AncestralGraph.from_text("A; B; C; A --> B; B --> C"),
        AncestralGraph.from_text("C; B; A; A --> B"),
        AncestralGraph.from_text("A; B; C; A <-> B; B --> C"),
    )
    # Multiply the matching report probabilities or one third of the
    # error probability, holding the graph fixed between answers.
    expected_weights = (0.7 * (0.6 / 3), 2 * 0.7 * 0.4, 3 * 0.1 * (0.6 / 3))
    assert update_ancestral_graph_weights(
        candidates,
        (1, 2, 3),
        (
            AncestralExpertFeedback(("A", "B"), FORWARD, 0.7),
            AncestralExpertFeedback(("B", "C"), NONE, 0.4),
        ),
    ) == pytest.approx(tuple(weight / sum(expected_weights) for weight in expected_weights))


def test_relation_posterior_preserves_structural_zeros_and_a_nonuniform_prior():
    prior = {FORWARD: 0.6, REVERSE: 0.4}
    assert ancestral_relation_posterior(prior, (FORWARD,), accuracy=0.25) == pytest.approx(
        {NONE: 0.0, FORWARD: 0.6, REVERSE: 0.4, BIDIRECTED: 0.0}
    )
    assert ancestral_relation_posterior(prior, (FORWARD,) * 2000, accuracy=0.6) == {
        NONE: 0.0, FORWARD: 1.0, REVERSE: 0.0, BIDIRECTED: 0.0,
    }


def test_query_utility_marginalizes_next_response_under_the_pair_prior():
    candidates = (
        AncestralGraph.from_text("A; B; C; A --> B"),
        AncestralGraph.from_text("A; B; C; A <-- B"),
    )
    # Independent exact-arithmetic calculation of Definition 4.2 with
    # prior (1/5, 4/5, 0, 0) on (FORWARD, REVERSE, NONE, BIDIRECTED).
    prior = (Fraction(1, 5), Fraction(4, 5), Fraction(0), Fraction(0))
    correct, wrong = Fraction(7, 10), Fraction(1, 10)
    expected = 0.0
    for report in range(4):
        likelihood = tuple(correct if truth == report else wrong for truth in range(4))
        predictive = sum(weight * chance for weight, chance in zip(prior, likelihood, strict=True))
        unnormalized = tuple(
            weight * (correct if truth == 0 else wrong) * chance
            for truth, (weight, chance) in enumerate(zip(prior, likelihood, strict=True))
        )
        posterior = tuple(weight / sum(unnormalized) for weight in unnormalized)
        expected -= float(predictive) * sum(float(prob) * log(prob) for prob in posterior if prob)
    scores = rank_ancestral_expert_queries(
        candidates,
        (1, 4),
        (AncestralExpertFeedback(("B", "A"), REVERSE, 0.7),),
        accuracy=0.7,
    )
    assert [score.pair for score in scores] == [("A", "C"), ("B", "C"), ("A", "B")]
    assert scores[-1].expected_entropy == pytest.approx(expected)
    assert scores[0].expected_entropy == scores[1].expected_entropy == 0


def test_local_log_pool_matches_geometric_weighting_and_respects_the_action_mask():
    policy = {FORWARD: 0.8, REVERSE: 0.2}
    expert = {FORWARD: 0.1, REVERSE: 0.4, BIDIRECTED: 0.5}
    assert pool_ancestral_relation_probabilities(policy, expert, policy_weight=0.5) == pytest.approx(
        {NONE: 0, FORWARD: 0.5, REVERSE: 0.5, BIDIRECTED: 0}
    )
    assert pool_ancestral_relation_probabilities(policy, expert, policy_weight=0.0) == pytest.approx(
        {NONE: 0, FORWARD: 0.2, REVERSE: 0.8, BIDIRECTED: 0}
    )


def test_invalid_graphs_and_impossible_observations_are_rejected():
    first = AncestralGraph.from_text("A --> B")
    with pytest.raises(AncestralExpertDomainError, match="same vertex set"):
        update_ancestral_graph_weights((first, AncestralGraph.from_text("A --> C")), (1, 1), ())
    with pytest.raises(AncestralExpertDomainError, match="undirected"):
        update_ancestral_graph_weights((AncestralGraph.from_text("A --- B"),), (1,), ())
    with pytest.raises(AncestralExpertDomainError, match="zero"):
        update_ancestral_graph_weights(
            (first,), (1,), (AncestralExpertFeedback(("A", "B"), BIDIRECTED, 1.0),),
        )
    with pytest.raises(AncestralExpertDomainError, match="zero"):
        rank_ancestral_expert_queries(
            (first, AncestralGraph.from_text("A <-- B")),
            (1, 1),
            (AncestralExpertFeedback(("A", "B"), FORWARD, 1.0),),
            accuracy=1.0,
        )
    with pytest.raises(AncestralExpertDomainError, match="accuracy"):
        ancestral_relation_posterior({FORWARD: 1}, (), accuracy=float("nan"))
