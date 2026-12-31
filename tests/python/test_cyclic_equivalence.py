"""Claassen–Mooij 2023, corrected arXiv:2309.03092v1, Figures 1–3."""

from collections.abc import Iterable
from itertools import combinations, product

import pytest

from causal_graph_algorithms import (
    DirectedBidirectedGraph,
    GraphValidationError,
    Mark,
    cyclic_markov_equivalent,
    cyclic_partial_ancestral_graph,
)
from causal_graph_algorithms.cyclic_equivalence import _CMAGPatterns


def _graph(nodes: str, edges: Iterable[str | tuple[str, str]]) -> DirectedBidirectedGraph:
    parsed = []
    for edge in edges:
        left, right = edge
        parsed.append((left, right))
    return DirectedBidirectedGraph(nodes=tuple(nodes), directed=parsed)


def _separated_by_paths(graph, left, right, given):
    """Independent d-separation oracle on the original directed arcs."""
    active_colliders = set(given)
    while True:
        expanded = active_colliders | {
            a for a, b in graph.directed if b in active_colliders
        }
        if active_colliders == expanded:
            break
        active_colliders = expanded

    def reaches(path, incoming_head):
        at = path[-1]
        if at == right:
            return True
        for other in graph.nodes:
            if other in path:
                continue
            for outgoing_head, arrival_head in ((False, True), (True, False)):
                arc = (other, at) if outgoing_head else (at, other)
                if arc not in graph.directed:
                    continue
                if len(path) > 1:
                    if incoming_head and outgoing_head:
                        if at not in active_colliders:
                            continue
                    elif at in given:
                        continue
                if reaches((*path, other), arrival_head):
                    return True
        return False

    return not reaches((left,), False)


def _separation_signature(graph):
    labels = tuple(sorted(graph.nodes))
    return tuple(
        _separated_by_paths(graph, left, right, {
            node for node, on in zip(pool, mask, strict=True) if on
        })
        for left, right in combinations(labels, 2)
        for pool in (tuple(node for node in labels if node not in (left, right)),)
        for mask in product((False, True), repeat=len(pool))
    )


def test_figure_one_equivalent_with_virtual_v_structures():
    first = _graph("ABCD", ("AC", "BD", "CD", "DC"))
    second = _graph("ABCD", ("AD", "BC", "CD", "DC"))
    assert _separation_signature(first) == _separation_signature(second)
    assert cyclic_markov_equivalent(first, second)
    assert not _separated_by_paths(first, "A", "B", {"C"})
    assert _separated_by_paths(first, "A", "B", {"C", "D"})

    cpag = cyclic_partial_ancestral_graph(first)
    assert cpag == cyclic_partial_ancestral_graph(second)
    assert cpag.virtual_v_structures == (("A", "C", "B"), ("A", "D", "B"))
    assert cpag.topology.edge("C", "D") == (Mark.TAIL, Mark.TAIL)


def test_figure_two_equivalent_with_u_structure_on_adfb():
    first = _graph("ABCDEF", ("AC", "AD", "DC", "CD", "ED", "DE", "FE", "EF", "BF"))
    second = _graph("ABCDEF", ("AD", "AC", "DC", "EC", "BE", "ED", "FE", "DF"))
    assert _separation_signature(first) == _separation_signature(second)
    assert cyclic_markov_equivalent(first, second)

    cpag = cyclic_partial_ancestral_graph(first)
    assert cpag == cyclic_partial_ancestral_graph(second)
    assert cpag.virtual_v_structures == (("A", "E", "B"),)
    assert cpag.topology.edge("A", "D") == (Mark.TAIL, Mark.ARROW)
    assert cpag.topology.edge("B", "F") == (Mark.TAIL, Mark.ARROW)


def test_corrected_rule_four_only_compares_to_virtual_v_structures():
    # In Figure 2, D and F both participate in a u-structure with
    # endpoints A and B. E is the sole dashed-underlined middle vertex.
    # D is an ancestor of F, but F cannot be the right-hand middle
    # vertex in the corrected rule. D's ancestry of E does enter the test.
    graph = _graph("ABCDEF", ("AC", "AD", "DC", "CD", "ED", "DE", "FE", "EF", "BF"))
    patterns = _CMAGPatterns(graph)
    d, e, f = (("A", node, "B") for node in ("D", "E", "F"))
    assert {d, e, f} <= patterns.virtual_colliders
    assert patterns.underlined == {e}
    assert "F" in patterns.descendants["D"]
    assert patterns.ancestry_signature() == {(d, e), (e, e), (f, e)}


def test_figure_three_orients_the_edge_between_cycles():
    graph = _graph("ABCDEF", ("AC", "AE", "BD", "BF", "CD", "DC", "DE", "EF", "FE"))
    cpag = cyclic_partial_ancestral_graph(graph)
    assert ("A", "D", "B") in cpag.virtual_v_structures
    assert ("A", "E", "B") in cpag.virtual_v_structures
    assert cpag.topology.edge("D", "E") == (Mark.TAIL, Mark.ARROW)


def test_dag_and_cyclic_domain():
    chain = _graph("ABC", ("AB", "BC"))
    fork = _graph("CBA", ("BA", "BC"))
    collider = _graph("ABC", ("AB", "CB"))
    assert cyclic_markov_equivalent(chain, fork)
    assert not cyclic_markov_equivalent(chain, collider)
    assert not cyclic_markov_equivalent(chain, _graph("XYZ", ("XY", "YZ")))
    with pytest.raises(GraphValidationError):
        cyclic_partial_ancestral_graph(
            DirectedBidirectedGraph(nodes=("A", "B"), bidirected=(("A", "B"),)),
        )


def test_cyclic_signatures_match_independent_oracle_on_all_four_node_graphs():
    nodes = "ABCD"
    arcs = tuple((a, b) for a in nodes for b in nodes if a != b)
    cpag_by_separations = {}
    separations_by_cpag = {}
    for included in product((False, True), repeat=len(arcs)):
        graph = _graph(nodes, tuple(
            arc for arc, keep in zip(arcs, included, strict=True) if keep
        ))
        oracle = _separation_signature(graph)
        cpag = cyclic_partial_ancestral_graph(graph)
        agreed_graph, agreed_cpag = cpag_by_separations.setdefault(oracle, (graph, cpag))
        assert cyclic_markov_equivalent(graph, agreed_graph)
        assert cpag == agreed_cpag
        assert separations_by_cpag.setdefault(cpag, oracle) == oracle
