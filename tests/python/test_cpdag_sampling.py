from itertools import combinations, product
from random import Random

import pytest

from causal_graph_algorithms import CPDAG, DAG, EndpointMarkedGraph, Mark, PDAGDomainError
from causal_graph_algorithms.cpdag_sampling import count_cpdag_dags, sample_cpdag_dag


class _Rank(Random):
    def __init__(self, rank):
        super().__init__(0)
        self.rank = rank

    def randrange(self, stop):
        assert 0 <= self.rank < stop
        return self.rank


def _graph_from_cliques(cliques):
    nodes = tuple(dict.fromkeys(v for clique in cliques for v in clique))
    pairs = sorted({tuple(sorted(pair)) for clique in cliques for pair in combinations(clique, 2)})
    return CPDAG.from_graph(EndpointMarkedGraph(
        nodes=nodes, edges=[(a, Mark.TAIL, b, Mark.TAIL) for a, b in pairs],
    ))


def _literal_amos(graph):
    nodes = graph.topology.nodes
    pairs = [(a, b) for a, _, b, _ in graph.topology.edges]
    skeleton = {frozenset(pair) for pair in pairs}
    for choices in product((False, True), repeat=len(pairs)):
        edges = tuple((b, a) if reverse else (a, b) for (a, b), reverse in zip(pairs, choices))
        parents = {v: {a for a, b in edges if b == v} for v in nodes}
        if any(frozenset(pair) not in skeleton for family in parents.values()
               for pair in combinations(family, 2)):
            continue
        unseen = set(nodes)
        while sinks := {v for v in unseen if parents[v].isdisjoint(unseen)}:
            unseen -= sinks
        if not unseen:
            yield frozenset(edges)


def test_clique_picking_paper_example_4():
    graph = _graph_from_cliques(("123", "2345", "2356"))
    expected = set(_literal_amos(graph))
    assert count_cpdag_dags(graph) == len(expected) == 54
    assert {
        frozenset(sample_cpdag_dag(graph, rng=_Rank(i)).topology.directed)
        for i in range(54)
    } == expected


def test_disconnected_components_and_fixed_arrows():
    graph = CPDAG.from_dag(DAG.from_text("A -> B; C -> D; E -> F; G -> F"))
    assert count_cpdag_dags(graph) == 4
    samples = [sample_cpdag_dag(graph, rng=_Rank(i)) for i in range(4)]
    assert len({frozenset(dag.topology.directed) for dag in samples}) == 4
    for dag in samples:
        assert {("E", "F"), ("G", "F")} <= set(dag.topology.directed)
        assert CPDAG.from_dag(dag).topology == graph.topology


def test_empty_and_unsupported_graph():
    dag = DAG.from_text("")
    assert count_cpdag_dags(CPDAG.from_dag(dag)) == 1
    assert sample_cpdag_dag(CPDAG.from_dag(dag), rng=_Rank(0)) == dag
    with pytest.raises(PDAGDomainError):
        count_cpdag_dags(dag)


def test_every_four_vertex_undirected_cpdag_matches_literal_orientations():
    nodes = ("A", "B", "C", "D")
    pairs = tuple(combinations(nodes, 2))
    for flags in product((False, True), repeat=len(pairs)):
        raw = EndpointMarkedGraph(
            nodes=nodes,
            edges=[(a, Mark.TAIL, b, Mark.TAIL) for (a, b), flag in zip(pairs, flags) if flag],
        )
        try:
            graph = CPDAG.from_graph(raw)
        except PDAGDomainError:
            continue
        expected = set(_literal_amos(graph))
        count = count_cpdag_dags(graph)
        assert count == len(expected)
        assert {
            frozenset(sample_cpdag_dag(graph, rng=_Rank(i)).topology.directed)
            for i in range(count)
        } == expected
