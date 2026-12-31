"""Examples from Claassen and Bucur (UAI 2022)."""

import pytest

from causal_graph_algorithms import ClosedPAG, EndpointMarkedGraph, Mark, MaximalAncestralGraph
from causal_graph_algorithms.errors import GraphValidationError, PAGDomainError
from causal_graph_algorithms import gps_completed_pag, gps_markov_class


def _mag(text):
    return MaximalAncestralGraph.from_graph(EndpointMarkedGraph.from_text(text))


def test_gps_table_one():
    graph = _mag("A -> B; B <-> C; C <-> D; B -> E; C -> E; D <-> E")
    result = gps_markov_class(graph)
    # Canonicalize endpoints because order within the triple is symmetric.
    listed = {
        (min(item.left, item.right), item.middle, max(item.left, item.right), item.order, item.collider)
        for item in result.ordered_triples
    }
    assert listed == {
        ("A", "B", "C", 0, True),
        ("A", "B", "E", 0, False),
        ("B", "C", "D", 0, True),
        ("B", "C", "E", 1, False),
        ("B", "E", "D", 0, True),
        ("C", "D", "E", 2, True),
    }
    assert result.core_pag.edge("C", "E") == (Mark.TAIL, Mark.CIRCLE)
    assert result.core_pag.edge("D", "E")[0] is Mark.ARROW
    completed = gps_completed_pag(graph)
    assert completed == ClosedPAG.from_mag(graph).topology


@pytest.mark.parametrize("text", [
    "A -> B <- C; C -> D",
    "A --- B; B --- C",
    "A -> B; B <-> C; B -> D; C -> D; D -> E",
])
def test_gps_compares_the_completed_graph_with_separator_orientations(text):
    graph = _mag(text)
    assert gps_completed_pag(graph) == ClosedPAG.from_mag(graph).topology


def test_gps_requires_a_validated_mag():
    with pytest.raises(PAGDomainError, match="MAG"):
        gps_markov_class(EndpointMarkedGraph.from_text("A -> B"))


def test_completed_gps_matches_fci_on_every_four_vertex_mag():
    from itertools import combinations, product

    nodes = ("A", "B", "C", "D")
    pairs = tuple(combinations(nodes, 2))
    mark_pairs = (
        None, (Mark.TAIL, Mark.ARROW), (Mark.ARROW, Mark.TAIL),
        (Mark.ARROW, Mark.ARROW), (Mark.TAIL, Mark.TAIL),
    )
    count = 0
    for edges in product(mark_pairs, repeat=len(pairs)):
        topology = EndpointMarkedGraph(nodes=nodes, edges=(
            (a, marks[0], b, marks[1])
            for (a, b), marks in zip(pairs, edges) if marks is not None
        ))
        try:
            graph = MaximalAncestralGraph.from_graph(topology)
        except GraphValidationError:
            continue
        count += 1
        assert gps_completed_pag(graph) == ClosedPAG.from_mag(graph).topology, graph
    assert count > 1000
