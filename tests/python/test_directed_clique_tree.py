from itertools import combinations

import pytest

from causal_graph_algorithms import DAG, DirectedBidirectedGraph, GraphValidationError, Mark
from causal_graph_algorithms.directed_clique_tree import directed_clique_decomposition


def oriented_pairs(result, edges):
    return {
        frozenset({(frozenset(result.cliques[a]), am), (frozenset(result.cliques[b]), bm)})
        for a, am, b, bm in edges
    }


def numbered_dag(*arrows):
    return DAG.from_graph(DirectedBidirectedGraph(
        nodes=tuple(sorted({vertex for edge in arrows for vertex in edge})),
        directed=arrows,
    ))


def connected(vertices, edges):
    if not vertices:
        return True
    reached = {min(vertices)}
    while True:
        enlarged = reached | {b for a, b in edges if a in reached} | {
            a for a, b in edges if b in reached
        }
        if enlarged == reached:
            return reached == vertices
        reached = enlarged


def clique_tree_union(cliques, nodes):
    indices = set(range(len(cliques)))
    pairs = tuple(combinations(sorted(indices), 2))
    # For a small fixture independently enumerate trees and test the
    # running-intersection property rather than using maximum weights.
    trees = []
    for candidate in combinations(pairs, len(cliques) - 1):
        if not connected(indices, candidate):
            continue
        for vertex in nodes:
            containing = {index for index, clique in enumerate(cliques) if vertex in clique}
            if not connected(containing, [(a, b) for a, b in candidate
                                          if a in containing and b in containing]):
                break
        else:
            trees.append(set(candidate))
    return set.union(*trees)


def test_squires_figure_1_clique_graph_is_union_of_both_clique_trees():
    dag = numbered_dag(
        ("1", "2"), ("1", "3"), ("2", "3"), ("2", "4"), ("3", "4"),
        ("2", "5"), ("2", "6"), ("5", "6"), ("5", "7"),
    )
    result = directed_clique_decomposition(dag)
    a, b, c, d = map(frozenset, ("256", "234", "123", "57"))
    assert oriented_pairs(result, result.clique_graph_edges) == {
        frozenset({(a, Mark.ARROW), (b, Mark.ARROW)}),
        frozenset({(c, Mark.TAIL), (b, Mark.ARROW)}),
        frozenset({(c, Mark.TAIL), (a, Mark.ARROW)}),
        frozenset({(a, Mark.TAIL), (d, Mark.ARROW)}),
    }
    assert {(i, j) for i, _, j, _ in result.clique_graph_edges} == clique_tree_union(
        result.cliques, dag.topology.nodes,
    )
    assert len(result.tree_edges) == 3


def test_squires_figure_3_chooses_no_conflicting_sources():
    dag = numbered_dag(
        ("1", "2"), ("2", "3"), ("2", "4"), ("3", "4"),
        ("2", "5"), ("4", "5"), ("2", "6"), ("4", "6"),
    )
    result = directed_clique_decomposition(dag)
    unions = [
        frozenset(vertex for index in component for vertex in result.cliques[index])
        for component in result.contracted_cliques
    ]
    assert {(unions[a], unions[b]) for a, b in result.contracted_arrows} == {
        (frozenset("12"), frozenset("234")),
        (frozenset("234"), frozenset("2456")),
    }


def test_squires_figure_4_residual_partition():
    dag = numbered_dag(
        ("1", "2"), ("1", "3"), ("1", "4"), ("2", "3"),
        ("3", "5"), ("3", "6"), ("5", "6"), ("5", "7"), ("6", "8"),
    )
    result = directed_clique_decomposition(dag)
    residuals = {
        frozenset(graph.topology.nodes): set(graph.topology.directed)
        for graph in result.residuals
    }
    assert residuals == {
        frozenset("1234"): {("1", "2"), ("1", "3"), ("1", "4"), ("2", "3")},
        frozenset("56"): {("5", "6")},
        frozenset("7"): set(),
        frozenset("8"): set(),
    }


def test_clique_decomposition_preserves_singleton_and_rejects_invalid_domain():
    isolated = DAG.from_text("x")
    result = directed_clique_decomposition(isolated)
    assert result.cliques == (("x",),)
    assert result.contracted_cliques == ((0,),)
    assert result.residuals == (isolated,)
    with pytest.raises(GraphValidationError):
        directed_clique_decomposition(DAG.from_text("x -> y <- z"))
    with pytest.raises(GraphValidationError):
        directed_clique_decomposition(DAG.from_text("a -> b; c -> d"))
