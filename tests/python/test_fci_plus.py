from itertools import combinations

import pytest

from causal_graph_algorithms import dsep_hierarchy, fci_plus_oracle_skeleton
from causal_graph_algorithms.conditional_independence import CIStatement
from causal_graph_algorithms.endpoint_marked import Mark
from causal_graph_algorithms.maximality import MaximalAncestralGraph
from causal_graph_algorithms.pag import ClosedPAG
from causal_graph_algorithms.separator_search import SearchBudgetExceeded

from .oracles import m_separated_by_simple_edge_paths


def _path_oracle(mag):
    nodes = mag.topology.nodes
    edges = tuple(
        (a, am is Mark.ARROW, b, bm is Mark.ARROW)
        for a, am, b, bm in mag.topology.edges
    )

    def oracle(statement):
        return m_separated_by_simple_edge_paths(
            nodes, edges, statement.left, statement.right, statement.given,
        )

    return oracle


def _skeleton_edges(graph):
    return {frozenset((a, b)) for a, _, b, _ in graph.edges}


def test_figure_4b_finds_the_nonadjacent_separator_node():
    # Claassen, Mooij & Heskes (UAI 2013), Figure 4(b).
    mag = MaximalAncestralGraph.from_text("X <-> U; V -> X; U -> Y; Y <-> V; Z -> U; Z -> V")
    nodes = ("X", "Y", "U", "V", "Z")
    oracle = _path_oracle(mag)
    expected = ("U", "V", "Z")
    valid = [given for n in range(4) for given in combinations(expected, n)
             if oracle(CIStatement("X", "Y", given))]
    assert valid == [expected]

    learned = fci_plus_oracle_skeleton(nodes, oracle, max_degree=3)
    xy = frozenset(("X", "Y"))
    assert xy in _skeleton_edges(learned.initial.skeleton)
    assert dsep_hierarchy(learned.initial, ("X", "Y", "U", "V")) == nodes
    assert learned.initial_augmented.edge("X", "Y") == (Mark.ARROW, Mark.ARROW)
    assert learned.dsep_links == (("X", "Y"),)
    assert learned.refined.separating_sets[xy] == expected
    assert _skeleton_edges(learned.refined.skeleton) == _skeleton_edges(mag.topology)
    expected_pag = ClosedPAG.from_mag(mag).topology
    oriented = learned.orient()
    assert all(oriented.edge(a, b) == expected_pag.edge(a, b) for a, b in combinations(nodes, 2))
    with pytest.raises(SearchBudgetExceeded, match="max_candidates=0"):
        fci_plus_oracle_skeleton(nodes, oracle, max_degree=3, max_candidates=0)


def test_empty_dsep_stage_and_query_budget():
    mag = MaximalAncestralGraph.from_text("A -> B; C -> B; B -> D")
    nodes = ("A", "B", "C", "D")
    seen = set()
    oracle = _path_oracle(mag)

    def single_query(statement):
        assert statement not in seen
        seen.add(statement)
        return oracle(statement)

    inferred = fci_plus_oracle_skeleton(nodes, single_query, max_degree=3)
    assert inferred.oracle_queries == len(seen)
    assert inferred.refined == inferred.initial
    assert inferred.dsep_links == ()
    expected_pag = ClosedPAG.from_mag(mag).topology
    oriented = inferred.orient()
    assert all(oriented.edge(a, b) == expected_pag.edge(a, b) for a, b in combinations(nodes, 2))
    with pytest.raises(SearchBudgetExceeded, match="max_queries=0"):
        fci_plus_oracle_skeleton(nodes, oracle, max_degree=3, max_queries=0)


def test_figure_5a_corrects_the_xz_separator_and_deletes_both_links():
    # Figure 5(a): V must also be included to block X <- V <-> Z.
    mag = MaximalAncestralGraph.from_text(
        "W -> S; W -> T; S <-> X; S -> Z; T -> X; T <-> Z; "
        "Z -> U; Z <-> V; X <-> U; V -> X; U -> Y; V <-> Y"
    )
    nodes = ("X", "Z", "Y", "S", "T", "U", "V", "W")
    oracle = _path_oracle(mag)
    assert not oracle(CIStatement("X", "Z", ("S", "T", "W")))
    available = tuple(v for v in nodes if v not in ("X", "Z"))
    minimal = []
    for size in range(len(available) + 1):
        for given in combinations(available, size):
            if not any(old <= set(given) for old in minimal) and oracle(CIStatement("X", "Z", given)):
                minimal.append(set(given))
    assert minimal == [{"S", "T", "V", "W"}]

    learned = fci_plus_oracle_skeleton(nodes, oracle, max_degree=4)
    xy = frozenset(("X", "Y"))
    xz = frozenset(("X", "Z"))
    assert {xy, xz} <= _skeleton_edges(learned.initial.skeleton)
    assert learned.dsep_links == (("X", "Z"), ("X", "Y"))
    assert learned.refined.separating_sets[xz] == ("S", "T", "V", "W")
    assert learned.refined.separating_sets[xy] == ("Z", "S", "T", "U", "V", "W")
    assert _skeleton_edges(learned.refined.skeleton) == _skeleton_edges(mag.topology)
