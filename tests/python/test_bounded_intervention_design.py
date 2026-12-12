from itertools import combinations, permutations

import pytest

from causal_graph_algorithms import CPDAG, DAG, DirectedBidirectedGraph, EndpointMarkedGraph, GraphValidationError
from causal_graph_algorithms.active_design import PerfectInterventionState
from causal_graph_algorithms.bounded_intervention_design import (
    bounded_chordal_intervention_search,
    bounded_chordal_intervention_targets,
    bounded_separating_system,
    minimum_ordered_pair_intervention_targets,
    uncovered_ordered_pairs,
)


def _covers(edges, targets):
    return all(any((u in experiment) != (v in experiment) for experiment in targets)
               for u, v in edges)


@pytest.mark.parametrize("count,limit", [(0, 1), (1, 1), (7, 1), (7, 2), (8, 3), (6, 8)])
def test_bounded_plan_separates_every_pair(count, limit):
    labels = tuple("fedcbagh"[:count])
    targets = bounded_separating_system(iter(labels), max_target_size=limit)
    assert all(1 <= len(target) <= limit for target in targets)
    assert _covers(combinations(labels, 2), targets)
    assert all(target == tuple(v for v in labels if v in target) for target in targets)


def test_lindgren_algorithm_2_respects_cap_but_can_use_more_experiments():
    leaves = tuple(f"iso{i}" for i in range(31))
    graph = EndpointMarkedGraph.from_text(
        "a --- b; a --- c; a --- d; b --- e; b --- f; " + "; ".join(leaves)
    )
    targets = bounded_chordal_intervention_targets(graph, max_target_size=3)
    assert {frozenset(target) for target in targets} == {frozenset("a"), frozenset("b")}
    edges = [(a, b) for a, _, b, _ in graph.edges]
    assert _covers(edges, targets)
    assert _covers(edges, (("a", "e", "f"),))
    # The smallest vertex cover is the adjacent pair of centers. Splitting
    # cannot remedy using two classes although a larger cover fits one target.
    assert all(not all(v in edge for edge in edges) for v in graph.nodes)
    assert [pair for pair in combinations(graph.nodes, 2)
            if all(set(pair).intersection(edge) for edge in edges)] == [("a", "b")]


def test_lindgren_splits_a_large_color_class_without_losing_coverage():
    graph = EndpointMarkedGraph.from_text("a --- x; b --- y; c --- z")
    targets = bounded_chordal_intervention_targets(graph, max_target_size=2)
    assert tuple(map(len, targets)) == (2, 1)
    assert _covers(((a, b) for a, _, b, _ in graph.edges), targets)


def test_hyttinen_figure_6_minimum_ordered_design():
    nodes = tuple("abcdef")
    actual = minimum_ordered_pair_intervention_targets(nodes)
    # Figure 6 assigns the six pairs from {1, 2, 3, 4} to the variables.
    assert actual == (("a", "b", "c"), ("a", "d", "e"), ("b", "d", "f"), ("c", "e", "f"))
    assert uncovered_ordered_pairs(nodes, targets=actual) == ()


def test_cut_coverage_preserves_endpoint_order_and_variable_order():
    nodes = ("C", "B", "A")
    targets = (("B", "A"), ("C",))
    missing = uncovered_ordered_pairs(nodes, targets=targets)
    assert missing == tuple(
        (a, b) for a, b in permutations(nodes, 2)
        if not any(a in target and b not in target for target in targets)
    )
    assert missing == (("B", "A"), ("A", "B"))
    assert uncovered_ordered_pairs(nodes, targets=("B",), required_pairs=[("C", "B")]) == (
        ("C", "B"),
    )


def test_design_validation_and_vacuous_ordered_pair_condition():
    assert minimum_ordered_pair_intervention_targets(()) == ()
    assert minimum_ordered_pair_intervention_targets(("x",)) == ()
    with pytest.raises(GraphValidationError, match="positive integer"):
        bounded_separating_system(("x",), max_target_size=True)
    with pytest.raises(GraphValidationError, match="duplicate"):
        minimum_ordered_pair_intervention_targets(("x", "x"))
    with pytest.raises(GraphValidationError, match="self-loops"):
        uncovered_ordered_pairs(("x",), targets=(), required_pairs=[("x", "x")])
    with pytest.raises(GraphValidationError, match="unknown"):
        uncovered_ordered_pairs(("x",), targets=("y",))


def _cut_arrows(dag, targets):
    return tuple((u, v) for u, v in dag.topology.directed if (u in targets) != (v in targets))


def test_shanmugam_chordal_search_uses_bichromatic_branch_scores():
    truth = DAG.from_text("a <- b <- c -> d -> e")
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(truth))
    probes = []

    def oracle(targets):
        probes.append(targets)
        return _cut_arrows(truth, targets)

    result = bounded_chordal_intervention_search(state, oracle, max_target_size=1)
    # The separating color is {b, d}. Their worst residual branches
    # both have three vertices, so graph order chooses b first.
    assert result.targets == tuple(probes) == (("b",), ("d",))
    assert result.state.dag_count == 1
    assert next(result.state.iter_compatible_dags()).topology.directed == truth.topology.directed


def test_shanmugam_chordal_search_rounds_down_the_per_color_quota():
    left = tuple("abcd")
    right = tuple("efgh")
    truth = DAG.from_graph(DirectedBidirectedGraph(
        nodes=left + right,
        directed=(*combinations(left, 2), *combinations(right, 2)),
    ))
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(truth))
    result = bounded_chordal_intervention_search(
        state, lambda targets: _cut_arrows(truth, targets), max_target_size=3,
    )
    # The first color-set includes two colors with two choices each.
    # Using ceil(3/2) instead of floor(3/2) would target four nodes.
    assert len(result.targets[0]) == 2
    assert all(1 <= len(targets) <= 3 for targets in result.targets)
    assert next(result.state.iter_compatible_dags()).topology.directed == truth.topology.directed


def test_shanmugam_chordal_search_rejects_nonmoral_start_or_incomplete_feedback():
    collider = PerfectInterventionState.from_cpdag(CPDAG.from_dag(DAG.from_text("a -> c <- b")))
    with pytest.raises(GraphValidationError, match="undirected"):
        bounded_chordal_intervention_search(collider, lambda _: (), max_target_size=1)
    path = PerfectInterventionState.from_cpdag(CPDAG.from_dag(DAG.from_text("a -> b -> c")))
    with pytest.raises(GraphValidationError, match="inconsistent"):
        bounded_chordal_intervention_search(path, lambda _: (), max_target_size=1)
