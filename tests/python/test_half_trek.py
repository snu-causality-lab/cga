"""Foygel, Draisma and Drton (2012), Examples 5 and 7."""

from collections import deque
from itertools import combinations, pairwise, permutations, product

import pytest

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    DAG,
    DirectedBidirectedGraph,
    IdentificationDomainError,
)
from causal_graph_algorithms.linear.half_trek import (
    HalfTrekIdentifiable,
    HalfTrekInconclusive,
    HalfTrekInfiniteToOne,
    classify_half_trek,
)


def _mixed(directed, bidirected, *, nodes="12345"):
    return DirectedBidirectedGraph(
        nodes=tuple(nodes),
        directed=tuple(tuple(edge) for edge in directed.split()),
        bidirected=tuple(tuple(edge) for edge in bidirected.split()),
    )


def _check_steps(graph, result):
    solved = set()
    for step in result.steps:
        vertex = step.vertex
        siblings = graph.bidirected_neighbors(vertex)
        htr = graph.directed_descendants_reflexive(siblings | {vertex}) - siblings - {vertex}
        assert vertex not in solved
        sources = set()
        used_right = set()
        assert len(step.half_treks) == len(graph.directed_parents(vertex))
        assert {trek.right_side[-1] for trek in step.half_treks} == graph.directed_parents(vertex)
        for trek in step.half_treks:
            assert trek.source not in siblings | {vertex} | sources
            assert trek.source not in htr - solved
            assert trek.source == trek.right_side[0] or graph.has_bidirected(
                trek.source, trek.right_side[0],
            )
            assert all(edge in graph.directed for edge in pairwise(trek.right_side))
            assert len(trek.right_side) == len(set(trek.right_side))
            assert not used_right.intersection(trek.right_side)
            sources.add(trek.source)
            used_right.update(trek.right_side)
        solved.add(vertex)


def _check_negative_cut(graph, result):
    assert result.required_flow == len(graph.directed)
    assert len(result.cut.left_pairs) + len(result.cut.right_vertices) == result.maximum_flow
    assert result.maximum_flow < result.required_flow
    # Remove the proposed cut and independently check that no remaining
    # source-to-sink path exists in the unsplit network of Theorem 8.
    blocked_right = set(result.cut.right_vertices)
    blocked_left = {frozenset(pair) for pair in result.cut.left_pairs}
    for v, w in combinations(graph.nodes, 2):
        if graph.has_bidirected(v, w) or frozenset((v, w)) in blocked_left:
            continue
        for head, source in ((v, w), (w, v)):
            pending = deque({source} | graph.bidirected_neighbors(source))
            visited = set()
            while pending:
                candidate = pending.popleft()
                if (head, candidate) in blocked_right or candidate in visited:
                    continue
                assert not graph.has_directed(candidate, head)
                visited.add(candidate)
                pending.extend(graph.directed_children(candidate))


def test_figure_2_returns_ordered_half_trek_witnesses():
    graph = _mixed("12 23 34 45", "12 34 14 45 15")
    result = classify_half_trek(AcyclicDirectedBidirectedGraph.from_graph(graph))
    assert isinstance(result, HalfTrekIdentifiable)
    assert set(result.order) == set(graph.nodes)
    assert result.order.index("3") < result.order.index("5") < result.order.index("2")
    _check_steps(graph, result)


@pytest.mark.parametrize(
    ("arrows", "sibling_edges", "verdict", "flow_bound"),
    [
        ("12 13 14 15 23 24 34 35", "23 25", HalfTrekInfiniteToOne, 7),
        ("12 13 14 15 23 45", "12 13 14 15", HalfTrekInconclusive, 6),
        ("21 12 41 51 13 31", "12", HalfTrekInfiniteToOne, 5),
        ("23 32 31 34 15 14 25 52 45", "45", HalfTrekInconclusive, 9),
    ],
)
def test_figure_4_distinguishes_negative_flow_from_inconclusive(
    arrows, sibling_edges, verdict, flow_bound,
):
    graph = _mixed(arrows, sibling_edges)
    result = classify_half_trek(graph)
    assert isinstance(result, verdict)
    if isinstance(result, HalfTrekInfiniteToOne):
        assert result.maximum_flow <= flow_bound
        _check_negative_cut(graph, result)
    else:
        assert isinstance(result, HalfTrekInconclusive)
        assert result.maximum_flow == flow_bound == len(graph.directed)
        _check_steps(graph, result)


def test_instrumental_bow_has_a_generic_identification_order():
    graph = _mixed("12 23", "23", nodes="123")
    result = classify_half_trek(graph)
    assert isinstance(result, HalfTrekIdentifiable)
    assert result.order == ("1", "2", "3")
    assert result.steps[-1].half_treks[0].source == "1"
    assert result.steps[-1].half_treks[0].right_side == ("1", "2")
    _check_steps(graph, result)


def test_dag_accepts_length_zero_directed_paths_to_parents():
    graph = DAG.from_text("A --> B")
    result = classify_half_trek(graph)
    assert isinstance(result, HalfTrekIdentifiable)
    assert result.steps[1].half_treks[0].right_side == ("A",)
    _check_steps(graph.topology, result)


def test_half_trek_rejects_other_graph_views():
    with pytest.raises(IdentificationDomainError, match="directed-bidirected"):
        classify_half_trek("A --> B")


def _definition_source_sets(graph, vertex):
    """Enumerate Definition 4's systems by assigning a trek to each parent."""
    parents = graph.directed_parents(vertex)
    routes = {parent: [] for parent in parents}
    for source in set(graph.nodes) - {vertex} - graph.bidirected_neighbors(vertex):
        pending = [(start,) for start in {source} | graph.bidirected_neighbors(source)]
        while pending:
            right_side = pending.pop()
            end = right_side[-1]
            if end in parents:
                routes[end].append((source, frozenset(right_side)))
            pending.extend((*right_side, child) for child in graph.directed_children(end)
                           if child not in right_side)
    supports = set()
    for assignment in product(*routes.values()):
        sources = frozenset(source for source, _ in assignment)
        right_sides = tuple(right for _, right in assignment)
        if len(sources) == len(assignment) and sum(map(len, right_sides)) == len(
            frozenset().union(*right_sides),
        ):
            supports.add(sources)
    return supports


def _definition_verdict(graph):
    source_sets = {v: _definition_source_sets(graph, v) for v in graph.nodes}
    htr = {
        v: graph.directed_descendants_reflexive({v} | graph.bidirected_neighbors(v))
        - {v} - graph.bidirected_neighbors(v)
        for v in graph.nodes
    }
    for order in permutations(graph.nodes):
        if all(
            any((ys & htr[v]) <= set(order[:i]) for ys in source_sets[v])
            for i, v in enumerate(order)
        ):
            return HalfTrekIdentifiable
    for choices in product(*(source_sets[v] for v in graph.nodes)):
        family = dict(zip(graph.nodes, choices, strict=True))
        if all(v not in family[w] or w not in family[v] for v, w in combinations(graph.nodes, 2)):
            return HalfTrekInconclusive
    return HalfTrekInfiniteToOne


def test_half_trek_agrees_with_definition_on_three_vertex_graphs():
    # Covers all 512 mixed graphs on these labels, including directed cycles,
    # bows, and graphs whose max-flow calculation must reroute existing paths.
    nodes = ("A", "B", "C")
    arrows = tuple(permutations(nodes, 2))
    sibling_pairs = tuple(combinations(nodes, 2))
    for mask in range(1 << (len(arrows) + len(sibling_pairs))):
        graph = DirectedBidirectedGraph(
            nodes=nodes,
            directed=[edge for i, edge in enumerate(arrows) if mask & (1 << i)],
            bidirected=[edge for i, edge in enumerate(sibling_pairs) if mask & (1 << (i + len(arrows)))],
        )
        result = classify_half_trek(graph)
        assert type(result) is _definition_verdict(graph), (graph, result)
        if isinstance(result, HalfTrekInfiniteToOne):
            _check_negative_cut(graph, result)
        else:
            _check_steps(graph, result)
