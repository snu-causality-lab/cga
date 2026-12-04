import itertools
import json
from pathlib import Path

import pytest

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    DAG,
    DirectedBidirectedGraph,
    IdentificationDomainError,
    IdentifiedEffect,
    NonIdentifiedEffect,
    identify_causal_effect,
)
from causal_graph_algorithms.id_pruning import id_pruning_plan, identify_causal_effect_with_pruning

from .id_oracles import (
    TinyADMG,
    evaluate_probability_expression,
    exact_binary_interventional_probability,
    exact_binary_observational_distribution,
)


def _cases():
    path = Path(__file__).parents[1] / "fixtures" / "papers" / "tikka_karvanen_2018_pruning.json"
    return json.loads(path.read_text())["figures"]


def _graph(case):
    return AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=case["nodes"], directed=case["directed"], bidirected=case["bidirected"],
    ))


@pytest.mark.parametrize("case", _cases(), ids=lambda case: f"figure_{case['figure']}")
def test_tikka_paper_pruning_plans(case):
    graph = _graph(case)
    plan = id_pruning_plan(graph, outcomes=case["outcomes"], interventions=case["interventions"])
    assert plan.candidates == tuple(case["candidates"])
    assert plan.reduced_interventions == tuple(case["remaining_interventions"])
    assert plan.added_directed == ()
    assert plan.added_bidirected == tuple(map(tuple, case["added_bidirected"]))
    expected_pruned = not case["added_bidirected"]
    assert plan.applied is expected_pruned
    assert set(plan.reduced_graph.topology.nodes) == (
        set(case["nodes"]) - set(case["candidates"]) if expected_pruned else set(case["nodes"])
    )


@pytest.mark.parametrize("case", _cases(), ids=lambda case: f"figure_{case['figure']}")
def test_tikka_pruned_id_matches_independent_finite_scm(case):
    graph = _graph(case)
    outcomes = tuple(case["outcomes"])
    interventions = tuple(case["interventions"])
    result = identify_causal_effect_with_pruning(graph, outcomes=outcomes, interventions=interventions)
    assert isinstance(result, IdentifiedEffect)
    assert result.graph is graph
    assert result.interventions == interventions
    assert result.outcomes == outcomes
    if case["figure"] in (2, 3):
        assert result.formula.free_variables.isdisjoint(case["candidates"])
    else:
        assert result == identify_causal_effect(graph, outcomes=outcomes, interventions=interventions)

    labels = graph.topology.nodes
    pos = {node: i for i, node in enumerate(labels)}
    oracle = TinyADMG(
        tuple(pos.values()),
        frozenset((pos[x], pos[y]) for x, y in case["directed"]),
        frozenset(tuple(sorted((pos[x], pos[y]))) for x, y in case["bidirected"]),
    )
    observations = exact_binary_observational_distribution(oracle, variant=1)
    for assignment in itertools.product((0, 1), repeat=len(outcomes + interventions)):
        values = dict(zip(outcomes + interventions, assignment, strict=True))
        expected = exact_binary_interventional_probability(
            oracle,
            outcomes=tuple(pos[node] for node in outcomes),
            interventions=tuple(pos[node] for node in interventions),
            values={pos[node]: value for node, value in values.items()},
            variant=1,
        )
        assert evaluate_probability_expression(
            result.formula, table=observations, node_labels=labels, environment=values,
        ) == expected


def test_successful_pruning_retains_original_hedge_on_failure():
    graph = AcyclicDirectedBidirectedGraph.from_text("W -> X -> Y; X <-> Y")
    assert id_pruning_plan(graph, outcomes="Y", interventions="X").applied
    result = identify_causal_effect_with_pruning(
        graph, outcomes=(node for node in ("Y",)), interventions=(node for node in ("X",)),
    )
    assert isinstance(result, NonIdentifiedEffect)
    assert result == identify_causal_effect(graph, outcomes="Y", interventions="X")
    assert result.witness.graph is graph


def test_ordinary_ancestral_reduction_and_empty_outcome():
    graph = DAG.from_text("Z -> X -> Y; Y -> D; W -> D")
    plan = id_pruning_plan(graph, outcomes="Y", interventions=("X", "D"))
    assert plan.ancestral_vertices == ("Z", "X", "Y")
    assert plan.candidates == ("Z",)
    assert plan.reduced_interventions == ("X",)
    assert plan.reduced_graph.topology.nodes == ("X", "Y")
    assert identify_causal_effect_with_pruning(graph, outcomes=(), interventions="X") == (
        identify_causal_effect(graph, outcomes=(), interventions="X")
    )
    with pytest.raises(IdentificationDomainError, match="disjoint"):
        id_pruning_plan(graph, outcomes="X", interventions="X")
