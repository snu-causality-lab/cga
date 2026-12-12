from itertools import combinations
from random import Random

import pytest

from causal_graph_algorithms.active_design import PerfectInterventionState
from causal_graph_algorithms.directed_bidirected import DAG, DirectedBidirectedGraph
from causal_graph_algorithms.endpoint_marked import EndpointMarkedGraph, Mark
from causal_graph_algorithms.errors import GraphValidationError
from causal_graph_algorithms.pdag import CPDAG
from causal_graph_algorithms.interventional_path_queries import learn_interventional_transitive_reduction
from causal_graph_algorithms.randomized_cut_design import randomized_cut_intervention_design


def test_random_split_followed_by_one_parallel_residual_experiment():
    nodes = ("A", "B", "C", "D")
    arrows = set(combinations(nodes, 2))
    clique = CPDAG.from_graph(EndpointMarkedGraph(
        nodes=nodes,
        edges=((a, Mark.TAIL, b, Mark.TAIL) for a, b in arrows),
    ))
    state = PerfectInterventionState.from_cpdag(clique)

    def oracle(targets):
        return tuple((a, b) for a, b in arrows if (a in targets) != (b in targets))

    design = randomized_cut_intervention_design(state, oracle, rng=Random(2))
    assert design.targets[0] == ("C", "D")
    assert len(design.targets) == 2
    assert design.state.dag_count == 1
    assert next(design.state.iter_compatible_dags()).topology.directed == arrows
    assert randomized_cut_intervention_design(design.state, oracle, rng=Random(2)).targets == ()


def test_path_query_positive_edges_recover_same_transitive_reduction():
    reduced = {("A", "B"), ("B", "C"), ("C", "D"), ("A", "E")}
    extra = {("A", "C"), ("B", "D")}
    result = learn_interventional_transitive_reduction(
        ("D", "B", "A", "E", "C"), lambda a, b: (a, b) in (reduced | extra),
    )
    assert result.topology.directed == reduced
    with pytest.raises(GraphValidationError, match="cycle"):
        learn_interventional_transitive_reduction(("A", "B"), lambda a, b: True)
    with pytest.raises(GraphValidationError, match="bool"):
        learn_interventional_transitive_reduction(("A", "B"), lambda a, b: 1)


def test_path_reduction_agrees_with_small_explicit_reachability():
    graph = DAG.from_graph(DirectedBidirectedGraph(
        nodes=("A", "B", "C", "D"),
        directed=(("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("A", "D")),
    ))
    result = learn_interventional_transitive_reduction(
        graph.topology.nodes, lambda a, b: b in graph.topology.directed_descendants_strict(a),
    )
    assert result.topology.directed == graph.topology.directed - {("A", "D")}
    assert all(
        graph.topology.directed_descendants_strict(a) == result.topology.directed_descendants_strict(a)
        for a in graph.topology.nodes
    )
