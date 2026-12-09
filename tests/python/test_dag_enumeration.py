from itertools import combinations, islice, product

import pytest

from causal_graph_algorithms import (
    CPDAG, DAG, MPDAG, EndpointMarkedGraph, Mark, PDAG, PDAGDomainError, iter_dag_extensions,
)


def _literal_extensions(graph):
    nodes = graph.topology.nodes
    fixed = []
    lines = []
    for a, a_mark, b, b_mark in graph.topology.edges:
        if a_mark is b_mark is Mark.TAIL:
            lines.append((a, b))
        else:
            fixed.append((a, b) if a_mark is Mark.TAIL else (b, a))
    skeleton = {frozenset(edge) for edge in fixed + lines}

    def colliders(edges):
        return {
            (v, frozenset(pair))
            for v in nodes
            for pair in combinations((a for a, b in edges if b == v), 2)
            if frozenset(pair) not in skeleton
        }

    expected = colliders(fixed)
    for flips in product((False, True), repeat=len(lines)):
        edges = fixed + [(b, a) if flip else (a, b) for (a, b), flip in zip(lines, flips)]
        if colliders(edges) != expected:
            continue
        remaining = set(nodes)
        while roots := remaining - {b for a, b in edges if a in remaining}:
            remaining -= roots
        if not remaining:
            yield frozenset(edges)


def test_wienobst_figure_1_lists_exactly_six_dags():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text(
        "a --- c; c --- f; b --- e; d -> a; b -> d; d -> c; d -> f; g -> d"
    ))
    results = list(iter_dag_extensions(graph))
    orientations = {frozenset(dag.topology.directed) for dag in results}
    assert len(results) == len(orientations) == 6
    assert orientations == set(_literal_extensions(graph))
    assert list(iter_dag_extensions(graph)) == results


def test_wienobst_figure_3_preserves_arrows_within_and_between_buckets():
    graph = MPDAG.from_graph(EndpointMarkedGraph.from_text(
        "a --- b; a --- d; b --- e; d --- e; c --- f; a -> e; e -> c; e -> f"
    ))
    results = list(iter_dag_extensions(graph))
    orientations = {frozenset(dag.topology.directed) for dag in results}
    assert len(results) == len(orientations) == 10
    assert orientations == set(_literal_extensions(graph))
    assert all({("a", "e"), ("e", "c"), ("e", "f")} <= arrows for arrows in orientations)


def test_complete_triangle_respects_background_directions():
    graph = MPDAG.from_graph(EndpointMarkedGraph.from_text("X -> Y; X --- Z; Y --- Z"))
    results = list(iter_dag_extensions(graph))
    assert len(results) == 3
    assert {frozenset(dag.topology.directed) for dag in results} == set(_literal_extensions(graph))


def test_empty_inputs_have_one_extension_and_raw_pdag_is_rejected():
    empty_dag = DAG.from_text("")
    empty = EndpointMarkedGraph(nodes=())
    assert list(iter_dag_extensions(CPDAG.from_dag(empty_dag))) == [empty_dag]
    assert list(iter_dag_extensions(MPDAG.from_graph(empty))) == [empty_dag]
    with pytest.raises(PDAGDomainError, match="CPDAG or MPDAG"):
        iter_dag_extensions(PDAG(empty))


def test_take_two_from_complete_graph_without_materializing_extensions(monkeypatch):
    # Eight labeled vertices admit 8! different DAGs, but only two are needed.
    nodes = tuple("abcdefgh")
    graph = CPDAG.from_graph(EndpointMarkedGraph(
        nodes=nodes, edges=((a, Mark.TAIL, b, Mark.TAIL) for a, b in combinations(nodes, 2)),
    ))
    constructed = 0
    make_dag = DAG.from_graph

    def observed_constructor(topology):
        nonlocal constructed
        constructed += 1
        assert constructed <= 2
        return make_dag(topology)

    monkeypatch.setattr(DAG, "from_graph", staticmethod(observed_constructor))
    extensions = iter_dag_extensions(graph)
    assert constructed == 0
    first, second = islice(extensions, 2)
    assert constructed == 2
    assert first != second
    assert first.topology.nodes == second.topology.nodes == nodes
