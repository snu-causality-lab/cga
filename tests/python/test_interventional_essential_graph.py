from collections import defaultdict
from itertools import combinations, product
from json import loads
from pathlib import Path

import pytest

from causal_graph_algorithms import (
    CPDAG,
    DAG,
    DirectedBidirectedGraph,
    GraphValidationError,
    Mark,
    MarkovEquivalenceDomainError,
    PDAG,
)
from causal_graph_algorithms.interventional_essential_graph import dag_interventional_essential_graph
from tests.python.oracles import has_topological_order


def _dag(nodes, edges):
    return DAG.from_graph(DirectedBidirectedGraph(nodes=nodes, directed=edges))


def _fixture():
    path = Path(__file__).parents[1] / "fixtures/papers/hauser_buhlmann_2012_essential_graph.json"
    return loads(path.read_text(encoding="utf-8"))


def _directions(graph):
    directed = set()
    undirected = set()
    for a, left, b, right in graph.topology.edges:
        if left is Mark.TAIL and right is Mark.TAIL:
            undirected.add(frozenset((a, b)))
        elif left is Mark.ARROW:
            directed.add((b, a))
        else:
            directed.add((a, b))
    return directed, undirected


def _signature(nodes, arrows, target):
    cut = [(a, b) for a, b in arrows if b not in target]
    skeleton = frozenset(frozenset(edge) for edge in cut)
    colliders = frozenset(
        (node, frozenset((a, b)))
        for node in nodes
        for (a, _), (b, _) in combinations(
            [(a, b) for a, b in cut if b == node], 2
        )
        if frozenset((a, b)) not in skeleton
    )
    return skeleton, colliders


def test_hauser_buhlmann_figures_2_and_3():
    figures = _fixture()
    observed = figures["figure_2"]
    experimental = figures["figure_3"]
    observational_essential = CPDAG.from_dag(_dag(observed["nodes"], observed["D"])).topology
    for name in ("D", "D1", "D2"):
        graph = _dag(observed["nodes"], observed[name])
        assert dag_interventional_essential_graph(graph, [()]).topology == observational_essential
    for name in ("D", "D1"):
        graph = _dag(observed["nodes"], observed[name])
        result = dag_interventional_essential_graph(graph, experimental["targets"])
        assert isinstance(result, PDAG)
        assert _directions(result) == (
            set(map(tuple, experimental["compelled"])),
            set(map(frozenset, experimental["undirected"])),
        )
    other = _dag(observed["nodes"], observed["D2"])
    assert dag_interventional_essential_graph(other, experimental["targets"]).topology != result.topology


def test_hauser_buhlmann_chain():
    example = _fixture()["section_3_4"]
    nodes = tuple(example["nodes"])
    graph = _dag(nodes, example["directed"])
    representatives = [
        frozenset((a, b) if i >= root else (b, a) for i, (a, b) in enumerate(zip(nodes, nodes[1:])))
        for root in range(len(nodes))
    ]
    for case in example["cases"]:
        targets = tuple(map(frozenset, case["targets"]))
        result = dag_interventional_essential_graph(graph, targets)
        assert _directions(result) == (
            set(map(tuple, case["compelled"])), set(map(frozenset, case["undirected"]))
        )
        assert sum(
            all(
                _signature(nodes, alternative, target) == _signature(nodes, graph.topology.directed, target)
                for target in targets
            )
            for alternative in representatives
        ) == case["class_size"]


def test_conservative_regimes_and_validation():
    graph = _dag(("second", "first"), (("first", "second"),))
    result = dag_interventional_essential_graph(graph, iter(("first", ("second",))))
    assert result.topology.nodes == ("second", "first")
    assert result.topology.edges == (("second", Mark.ARROW, "first", Mark.TAIL),)
    assert dag_interventional_essential_graph(_dag((), ()), [()]).topology.nodes == ()
    for bad in ((), "first", b"", 1, ("first", ("first", "second"))):
        with pytest.raises(MarkovEquivalenceDomainError):
            dag_interventional_essential_graph(graph, bad)
    with pytest.raises(GraphValidationError):
        dag_interventional_essential_graph(graph, [(), "absent"])
    with pytest.raises(MarkovEquivalenceDomainError):
        dag_interventional_essential_graph(graph.topology, [()])


def test_all_four_vertex_dags_against_cut_signature_classes():
    nodes = ("a", "b", "c", "d")
    pairs = tuple(combinations(nodes, 2))
    dags = []
    for choices in product(range(3), repeat=len(pairs)):
        arrows = frozenset(
            (a, b) if choice == 1 else (b, a)
            for (a, b), choice in zip(pairs, choices)
            if choice
        )
        if has_topological_order(nodes, arrows):
            dags.append(_dag(nodes, arrows))
    assert len(dags) == 543
    regimes = tuple(
        frozenset(target) for size in range(len(nodes) + 1) for target in combinations(nodes, size)
    )
    families = [
        *((frozenset(), target) for target in regimes),
        (frozenset(("a", "b")), frozenset(("c", "d"))),
        (frozenset(("a", "b")), frozenset(("b", "c")), frozenset(("a", "c"))),
    ]
    for family in families:
        groups = defaultdict(list)
        for graph in dags:
            key = tuple(_signature(nodes, graph.topology.directed, target) for target in family)
            groups[key].append(graph)
        for members in groups.values():
            edge_sets = [set(graph.topology.directed) for graph in members]
            compelled = set.intersection(*edge_sets)
            undirected = {frozenset(edge) for edge in edge_sets[0] - compelled}
            for graph in members:
                result = dag_interventional_essential_graph(graph, family)
                assert _directions(result) == (compelled, undirected)
