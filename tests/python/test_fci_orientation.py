from itertools import combinations

import pytest

from causal_graph_algorithms import EndpointMarkedGraph, Mark, PAGDomainError
from causal_graph_algorithms.pag import orient_fci_skeleton

from .oracles import m_separated_by_simple_edge_paths
from .test_closed_pag_contract import (
    NODES4,
    _fixture_mark_atoms,
    _load_fixture,
    _mixed_atoms_from_fixture,
    _n4_oracle_census,
    _topology_mark_atoms,
)


def _orient_from_literal_paths(nodes, edges, *, largest=False):
    pairs = {(a, b) for a, _, b, _ in edges}
    skeleton = EndpointMarkedGraph(
        nodes=nodes, edges=[(a, Mark.CIRCLE, b, Mark.CIRCLE) for a, b in pairs],
    )
    separating_sets = {}
    for a, b in combinations(nodes, 2):
        if (a, b) in pairs:
            continue
        available = tuple(v for v in nodes if v not in (a, b))
        sizes = range(len(available) + 1)
        separating_sets[a, b] = next(
            given
            for size in (reversed(sizes) if largest else sizes)
            for given in combinations(available, size)
            if m_separated_by_simple_edge_paths(nodes, edges, (a,), (b,), given)
        )
    return orient_fci_skeleton(skeleton, separating_sets=separating_sets)


@pytest.mark.parametrize("case_name", ["undirected_c4", "r5_then_r6_tail_circle"])
def test_selection_rules_from_independent_separator_sets(case_name):
    case = _load_fixture("zhang_2008_r5_r6_regressions.json")[case_name]
    nodes = tuple(case["nodes"])
    edges = _mixed_atoms_from_fixture(nodes, case["seed_mag"])
    actual = _orient_from_literal_paths(nodes, edges)
    assert _topology_mark_atoms(actual) == _fixture_mark_atoms(case["expected_full_pag"])


def test_fci_closure_with_smallest_and_largest_separators():
    for members, expected in _n4_oracle_census().classes.values():
        for largest in (False, True):
            actual = _orient_from_literal_paths(NODES4, members[0], largest=largest)
            assert _topology_mark_atoms(actual) == expected


def test_r0_and_input_validation():
    skeleton = EndpointMarkedGraph.from_text("A o-o B; B o-o C")
    assert orient_fci_skeleton(skeleton, separating_sets={("C", "A"): ()}).edge(
        "A", "B"
    ) == (Mark.CIRCLE, Mark.ARROW)
    assert orient_fci_skeleton(
        skeleton, separating_sets={("A", "C"): "B"}
    ) == skeleton
    assert all(mark is Mark.CIRCLE for edge in skeleton.edges for mark in (edge[1], edge[3]))
    for bad in ({}, {("A", "B"): ()}, {("A", "C"): "A"}, {("A", "C"): "unknown"},
                {("A", "C"): (), ("C", "A"): "B"}):
        with pytest.raises(PAGDomainError):
            orient_fci_skeleton(skeleton, separating_sets=bad)
    marked = EndpointMarkedGraph.from_text("A --> B; B o-o C")
    with pytest.raises(PAGDomainError):
        orient_fci_skeleton(marked, separating_sets={("A", "C"): ()})
