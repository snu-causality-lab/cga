from itertools import combinations

import pytest

from causal_graph_algorithms import (
    DAG,
    DAGIndependenceMapViolation,
    DirectedBidirectedGraph,
    SeparationDomainError,
    d_separated,
    find_dag_independence_map_violation,
)

from .smucler_oracles import d_separated as literal_d_separated
from .smucler_oracles import subsets


def _dag(edges=(), nodes=("X", "M", "Y")):
    return DAG.from_graph(DirectedBidirectedGraph(nodes=nodes, directed=edges))


def test_independence_map_witness_distinguishes_chain_and_collider_both_ways():
    chain = _dag((("X", "M"), ("M", "Y")))
    collider = _dag((("X", "M"), ("Y", "M")))

    assert find_dag_independence_map_violation(chain, collider) == (
        DAGIndependenceMapViolation("X", "Y", ())
    )
    assert find_dag_independence_map_violation(collider, chain) == (
        DAGIndependenceMapViolation("X", "Y", ("M",))
    )


def test_independence_map_containment_is_one_way_and_accepts_different_node_orders():
    empty = _dag()
    chain = _dag((("X", "M"), ("M", "Y")), nodes=("Y", "X", "M"))
    fork = _dag((("M", "X"), ("M", "Y")))

    assert find_dag_independence_map_violation(empty, chain) is None
    assert find_dag_independence_map_violation(chain, empty) is not None
    assert find_dag_independence_map_violation(chain, fork) is None
    assert find_dag_independence_map_violation(fork, chain) is None


def test_independence_map_of_itself_with_a_descendant_collider_endpoint():
    graph = _dag(
        (("X3", "X4"), ("X4", "X1"), ("X1", "X2"), ("X3", "X2")),
        nodes=("X1", "X2", "X3", "X4"),
    )
    assert not d_separated(graph, "X1", "X3")
    assert find_dag_independence_map_violation(graph, graph) is None


def test_independence_map_requires_two_dags_on_the_same_vertices():
    graph = _dag()
    with pytest.raises(SeparationDomainError, match="two DAG"):
        find_dag_independence_map_violation(graph.topology, graph)
    with pytest.raises(SeparationDomainError, match="same labeled vertices"):
        find_dag_independence_map_violation(graph, _dag(nodes=("X", "M", "Z")))


def test_independence_map_witness_matches_literal_path_ci_inclusion():
    nodes = ("X", "M", "Y")
    graphs = (
        _dag(),
        _dag((("X", "M"),)),
        _dag((("X", "M"), ("M", "Y"))),
        _dag((("X", "M"), ("Y", "M"))),
        _dag((("M", "X"), ("M", "Y"))),
        _dag((("X", "M"), ("M", "Y"), ("X", "Y"))),
    )
    query_sets = [(left, right, given)
                  for left, right in combinations(nodes, 2)
                  for given in subsets(set(nodes) - {left, right})]
    ci_models = [
        {(frozenset((left, right)), given) for left, right, given in query_sets
         if literal_d_separated(nodes, graph.topology.directed, (left,), (right,), given)}
        for graph in graphs
    ]
    for reference, reference_ci in zip(graphs, ci_models):
        for candidate, candidate_ci in zip(graphs, ci_models):
            witness = find_dag_independence_map_violation(reference, candidate)
            missing = candidate_ci - reference_ci
            assert (witness is None) == (not missing)
            if witness is not None:
                assert (frozenset((witness.left, witness.right)),
                        frozenset(witness.conditioned_on)) in missing
