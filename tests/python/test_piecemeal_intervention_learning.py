from fractions import Fraction

import pytest

from causal_graph_algorithms.directed_bidirected import AcyclicDirectedBidirectedGraph, DAG
from causal_graph_algorithms.errors import GraphValidationError
from causal_graph_algorithms.piecemeal_intervention_learning import (
    WeightedInterventionalCI,
    classify_piecemeal_experiment,
    minimum_weight_ci_violations,
)


def test_weighted_overlap_preserves_paths_out_of_intervened_variables():
    forward = DAG.from_text("A -> M; M -> B")
    backward = DAG.from_text("B -> M; M -> A")
    # The first two sources measure only A and B. M is latent to those sources.
    tests = (
        WeightedInterventionalCI("A", "B", independent=False, targets=("A",), weight=Fraction(5, 2)),
        WeightedInterventionalCI("A", "B", independent=True, targets=("A",), weight=1),
        WeightedInterventionalCI("A", "B", independent=True, given=("M",), weight=2),
    )
    result = minimum_weight_ci_violations((backward, forward), tests)
    assert result.cost == 1
    assert result.candidate_indices == (1,)
    assert result.violated_constraint_indices == ((1,),)


def test_overlapping_regime_mutilation_cuts_bidirected_edges_only_at_targets():
    graph = AcyclicDirectedBidirectedGraph.from_text("A <-> B; A -> Z")
    tests = (
        WeightedInterventionalCI("A", "B", independent=True, targets=("A",)),
        WeightedInterventionalCI("A", "Z", independent=False, targets=("A",)),
    )
    assert minimum_weight_ci_violations((graph,), tests).cost == 0
    reordered = AcyclicDirectedBidirectedGraph.from_text("Z <- A; B <-> A")
    assert minimum_weight_ci_violations((graph, reordered), tests).candidate_indices == (0, 1)
    with pytest.raises(GraphValidationError, match="same vertices"):
        minimum_weight_ci_violations((graph, DAG.from_text("A -> Z")), tests)


def test_piecemeal_experiment_distinguishes_edge_states_with_two_measured_variables():
    forward, backward = DAG.from_text("A -> B"), DAG.from_text("B -> A")
    previous = classify_piecemeal_experiment((forward, backward), "A", "B")
    assert previous.dependent_indices == (0, 1)
    assert previous.independent_indices == ()
    assert previous.possible_edge_states == ("forward", "backward")

    proposed = classify_piecemeal_experiment((forward, backward), "A", "B", intervene="A")
    assert proposed.dependent_indices == (0,)
    assert proposed.independent_indices == (1,)
    assert classify_piecemeal_experiment((backward,), "A", "B", intervene="A").dependent_indices == ()
    with pytest.raises(GraphValidationError, match="measured"):
        classify_piecemeal_experiment((forward,), "A", "B", intervene="U")
