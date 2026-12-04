from itertools import combinations, product
from json import loads
from pathlib import Path

import pytest

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    AncestralDomainError,
    DAG,
    DirectedBidirectedGraph,
    EndpointMarkedGraph,
    Mark,
    MaximalAncestralGraph,
)
from causal_graph_algorithms.admg_projection import admg_to_mag
from tests.python.oracles import (
    m_separation_signature_by_all_conditioning_subsets,
    strict_ancestors_by_simple_paths,
)


def _admg(nodes, directed=(), bidirected=()):
    return AcyclicDirectedBidirectedGraph.from_graph(
        DirectedBidirectedGraph(nodes=nodes, directed=directed, bidirected=bidirected)
    )


def _atoms(directed, bidirected):
    return (
        *((left, False, right, True) for left, right in directed),
        *((left, True, right, True) for left, right in bidirected),
    )


def _check_signature(graph, mag):
    source = graph.topology
    projected = mag.topology
    assert projected.nodes == source.nodes
    source_atoms = _atoms(source.directed, source.bidirected)
    projected_atoms = tuple(
        (a, mark_a is Mark.ARROW, b, mark_b is Mark.ARROW)
        for a, mark_a, b, mark_b in projected.edges
    )
    assert m_separation_signature_by_all_conditioning_subsets(
        source.nodes, source_atoms
    ) == m_separation_signature_by_all_conditioning_subsets(
        source.nodes, projected_atoms
    )
    projected_directed = frozenset(
        (left, right) if not mark_left else (right, left)
        for left, mark_left, right, mark_right in projected_atoms
        if mark_left != mark_right
    )
    for node in source.nodes:
        assert strict_ancestors_by_simple_paths(
            source.nodes, frozenset(source.directed), (node,)
        ) == strict_ancestors_by_simple_paths(
            source.nodes, projected_directed, (node,)
        )


def test_hu_evans_figure_2():
    fixture = Path(__file__).parents[1] / "fixtures/papers/hu_evans_2020_mag_projection.json"
    for case in loads(fixture.read_text(encoding="utf-8"))["cases"]:
        graph = _admg(case["nodes"], case["directed"], case["bidirected"])
        projected = admg_to_mag(graph)
        assert isinstance(projected, MaximalAncestralGraph)
        expected = EndpointMarkedGraph(
            nodes=case["nodes"],
            edges=(
                *((a, Mark.TAIL, b, Mark.ARROW) for a, b in case["projected_directed"]),
                *((a, Mark.ARROW, b, Mark.ARROW) for a, b in case["projected_bidirected"]),
            ),
        )
        assert projected.topology == expected, case["panel"]
        _check_signature(graph, projected)


def test_bow_dag_and_empty_views():
    bow = _admg(("Y", "X"), (("X", "Y"),), (("X", "Y"),))
    dag = DAG.from_graph(DirectedBidirectedGraph(nodes=("Y", "X"), directed=(("X", "Y"),)))
    assert admg_to_mag(bow).topology == admg_to_mag(dag).topology
    assert admg_to_mag(bow).topology.edges == (("Y", Mark.ARROW, "X", Mark.TAIL),)
    assert admg_to_mag(_admg(())).topology.nodes == ()
    with pytest.raises(AncestralDomainError):
        admg_to_mag(bow.topology)


def test_all_ordered_four_vertex_admgs():
    nodes = ("a", "b", "c", "d")
    pairs = tuple(combinations(nodes, 2))
    for choices in product(range(4), repeat=len(pairs)):
        directed = tuple(pair for pair, choice in zip(pairs, choices) if choice & 1)
        bidirected = tuple(pair for pair, choice in zip(pairs, choices) if choice & 2)
        graph = _admg(nodes, directed, bidirected)
        _check_signature(graph, admg_to_mag(graph))
