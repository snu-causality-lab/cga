"""Check front-door search against FD(1)–FD(3) in https://arxiv.org/abs/2211.16468v4."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations, product

from causal_graph_algorithms import DAG, DirectedBidirectedGraph, find_frontdoor_adjustment_set

from .oracles import m_separated_by_canonical_dag
from .sequential_adjustment_oracles import directed_paths

_DirectedEdges = tuple[tuple[str, str], ...]
_Vertices = frozenset[str]
_FOUR_VERTICES = ("A", "B", "C", "D")


def _greatest_frontdoor_set(
    directed: _DirectedEdges,
    interventions: _Vertices,
    outcomes: _Vertices,
    allowed: _Vertices,
    required: _Vertices,
) -> _Vertices | None:
    """Return the inclusion-greatest valid subset, or None if there is no witness."""
    nodes = tuple((interventions | outcomes | allowed).union(node for edge in directed for node in edge))
    edge_set = frozenset(directed)
    paths = [path for x, y in product(interventions, outcomes) for path in directed_paths(edge_set, x, y)]

    # The Boolean at each endpoint indicates an arrowhead.
    atoms = tuple((source, False, target, True) for source, target in directed)
    cut_interventions = tuple(edge for edge in atoms if edge[0] not in interventions)
    optional = sorted(allowed - required)
    valid_sets = []
    for size in range(len(optional) + 1):
        for extra in combinations(optional, size):
            adjustment = required.union(extra)
            if any(adjustment.isdisjoint(path) for path in paths):
                continue
            if not m_separated_by_canonical_dag(
                nodes, cut_interventions, adjustment, interventions, ()
            ):
                continue
            cut_adjustment = tuple(edge for edge in atoms if edge[0] not in adjustment)
            if m_separated_by_canonical_dag(
                nodes, cut_adjustment, adjustment, outcomes, interventions
            ):
                valid_sets.append(adjustment)

    if not valid_sets:
        return None
    largest = max(valid_sets, key=len)
    assert all(adjustment <= largest for adjustment in valid_sets)
    return largest


def _four_vertex_dags() -> Iterator[_DirectedEdges]:
    """Enumerate every DAG consistent with the fixed order A, B, C, D."""
    possible_edges = tuple(combinations(_FOUR_VERTICES, 2))
    for include_edge in product((False, True), repeat=len(possible_edges)):
        yield tuple(edge for edge, include in zip(possible_edges, include_edge, strict=True) if include)


def _four_vertex_queries() -> Iterator[tuple[_Vertices, _Vertices, _Vertices, _Vertices]]:
    # Every vertex is an intervention, outcome, required, optional, or excluded.
    for assignments in product(range(5), repeat=len(_FOUR_VERTICES)):
        interventions, outcomes, required, optional = (
            frozenset(node for node, role in zip(_FOUR_VERTICES, assignments, strict=True) if role == group)
            for group in range(4)
        )
        if interventions and outcomes:
            yield interventions, outcomes, required | optional, required


def test_four_vertex_dags_match_definition() -> None:
    queries = tuple(_four_vertex_queries())
    for directed in _four_vertex_dags():
        graph = DAG.from_graph(DirectedBidirectedGraph(nodes=_FOUR_VERTICES, directed=directed))
        for interventions, outcomes, allowed, required in queries:
            expected = _greatest_frontdoor_set(directed, interventions, outcomes, allowed, required)
            actual = find_frontdoor_adjustment_set(
                graph, interventions=interventions, outcomes=outcomes, allowed=allowed, required=required
            )
            assert actual == expected, (directed, interventions, outcomes, allowed, required)


def test_joint_endpoints_require_an_additional_observed_candidate() -> None:
    interventions = frozenset({"X1", "X2"})
    outcomes = frozenset({"Y1", "Y2"})
    directed = (
        ("X1", "U"), ("U", "M"), ("M", "Y1"),
        ("X2", "N"), ("N", "Y2"),
        ("P", "M"), ("P", "A"), ("A", "Y1"),
    )
    nodes = ("X1", "X2", "Y1", "Y2", "A", "M", "N", "P", "U")
    graph = DAG.from_graph(DirectedBidirectedGraph(nodes=nodes, directed=directed))
    required = frozenset({"M"})

    # U and P are latent. Including A removes A -> Y1 from the FD(3) graph.
    for allowed, expected in (
        (frozenset({"M", "N", "A"}), frozenset({"M", "N", "A"})),
        (frozenset({"M", "N"}), None),
    ):
        assert _greatest_frontdoor_set(directed, interventions, outcomes, allowed, required) == expected
        assert find_frontdoor_adjustment_set(
            graph, interventions=interventions, outcomes=outcomes, allowed=allowed, required=required
        ) == expected
