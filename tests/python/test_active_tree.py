from itertools import product

import pytest

from causal_graph_algorithms import CPDAG, DAG, DirectedBidirectedGraph, EndpointMarkedGraph
from causal_graph_algorithms.active_tree import (
    select_tree_root_intervention,
    update_tree_root_candidates,
)
from causal_graph_algorithms.errors import GraphValidationError


def _tree(text):
    return CPDAG.from_graph(EndpointMarkedGraph.from_text(text))


def test_path_feedback_narrows_roots():
    graph = _tree("A --- B; B --- C; C --- D")
    target = select_tree_root_intervention(graph)
    assert target == "B"
    roots = update_tree_root_candidates(graph, target, parent="C")
    assert roots == ("C", "D")
    assert select_tree_root_intervention(graph, candidates=roots) == "C"
    roots = update_tree_root_candidates(graph, "C", parent="D", candidates=roots)
    assert roots == ("D",)
    assert select_tree_root_intervention(graph, candidates=roots) is None


def test_oracle_feedback_matches_all_acyclic_moral_orientations():
    graph = _tree("A --- B; B --- C; C --- D; C --- E; E --- F")
    nodes = graph.topology.nodes
    edges = tuple((a, b) for a, _, b, _ in graph.topology.edges)
    orientations = []
    for direction in product((False, True), repeat=len(edges)):
        arrows = tuple((b, a) if flip else (a, b) for (a, b), flip in zip(edges, direction))
        parents = {node: tuple(a for a, b in arrows if b == node) for node in nodes}
        if all(len(values) <= 1 for values in parents.values()):
            dag = DAG.from_graph(DirectedBidirectedGraph(nodes=nodes, directed=arrows))
            root = next(node for node in nodes if not parents[node])
            orientations.append((root, dag))
    assert len(orientations) == len(nodes)
    by_root = dict(orientations)
    for root, actual in orientations:
        possible = tuple(nodes)
        actual_arrows = actual.topology.directed
        while (target := select_tree_root_intervention(graph, candidates=possible)) is not None:
            parent = next((a for a, b in actual_arrows if b == target), None)
            def parent_of_target(dag):
                return next((a for a, b in dag.topology.directed if b == target), None)

            expected = tuple(node for node in possible if parent_of_target(by_root[node]) == parent)
            previous_size = len(possible)
            possible = update_tree_root_candidates(graph, target, parent=parent, candidates=possible)
            assert possible == expected
            assert len(possible) <= previous_size // 2
        assert possible == (root,)


def test_rejects_missing_or_incompatible_feedback():
    graph = _tree("A --- B; B --- C; C --- D")
    with pytest.raises(GraphValidationError):
        update_tree_root_candidates(graph, "B", parent="D")
    with pytest.raises(GraphValidationError):
        update_tree_root_candidates(graph, "B", parent="A", candidates=("B", "C"))
    with pytest.raises(GraphValidationError):
        select_tree_root_intervention(graph, candidates=("A", "C"))
    with pytest.raises(GraphValidationError):
        select_tree_root_intervention(_tree("A --- B; B --- C; A --- C"))
