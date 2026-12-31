"""Oracle regressions for SNAP(0) and PC-BK."""

import pytest

from causal_graph_algorithms import (
    CIStatement,
    DAG,
    DirectedBidirectedGraph,
    Mark,
    SeparationCIOracle,
    pc_with_background_knowledge,
    snap_zero,
)
from causal_graph_algorithms.conditional_independence import CIDomainError


def _dag(nodes, arrows):
    return DAG.from_graph(DirectedBidirectedGraph(nodes=nodes, directed=arrows))


def test_snap_zero_prunes_collider_and_isolated_vertex():
    graph = _dag(("X", "Y", "Z", "I"), (("X", "Y"), ("Z", "Y")))
    calls = []

    def oracle(statement):
        calls.append(statement)
        return SeparationCIOracle(graph)(statement)

    result = snap_zero(graph.topology.nodes, oracle, targets="X")
    assert result.graph.nodes == ("X",)
    assert result.graph.edges == ()
    assert result.retained == ("X",)
    assert len(calls) == 6 and all(not query.given for query in calls)


def test_snap_zero_can_have_bidirected_marks_on_a_spurious_edge():
    # The two unshielded triples orient opposite heads on the marginal A--B edge.
    # See SNAP Appendix 8.1 Figure 5 for the same phenomenon.
    graph = _dag(
        ("U", "A", "B", "V", "C"),
        (("U", "A"), ("C", "A"), ("C", "B"), ("V", "B")),
    )
    result = snap_zero(graph.topology.nodes, SeparationCIOracle(graph), targets=("A", "B"))
    assert result.retained == graph.topology.nodes
    assert result.graph.edge("A", "B") == (Mark.ARROW, Mark.ARROW)
    assert result.graph.edge("U", "A") == (Mark.TAIL, Mark.ARROW)


def test_pc_bk_recovers_the_separator_of_the_known_gap_in_figure_one():
    # Figure 1: knowing X and Y are nonadjacent must not create X -> V <- Y.
    graph = _dag(("X", "V", "Y"), (("X", "V"), ("V", "Y")))
    calls = []

    def oracle(statement):
        calls.append(statement)
        return SeparationCIOracle(graph)(statement)

    result = pc_with_background_knowledge(graph.topology.nodes, oracle, gaps=[("X", "Y")])
    assert result.separating_sets[frozenset(("X", "Y"))] == ("V",)
    assert result.graph.topology.edge("X", "V") == (Mark.TAIL, Mark.TAIL)
    assert result.graph.topology.edge("V", "Y") == (Mark.TAIL, Mark.TAIL)
    assert calls.index(CIStatement("X", "Y")) > calls.index(CIStatement("X", "V"))
    assert calls[-1] == CIStatement("X", "Y", "V")


def test_pc_bk_honors_direct_arrows_and_skips_known_adjacencies():
    graph = _dag(("X", "V", "Y"), (("X", "V"), ("V", "Y")))
    calls = []

    def oracle(statement):
        calls.append(statement)
        return SeparationCIOracle(graph)(statement)

    result = pc_with_background_knowledge(
        graph.topology.nodes, oracle, required_arrows=[("X", "V")],
        adjacencies=[("V", "Y")], gaps=[("X", "Y")],
    )
    assert all(query.left | query.right == {"X", "Y"} for query in calls)
    assert result.graph.topology.edge("X", "V") == (Mark.TAIL, Mark.ARROW)
    assert result.graph.topology.edge("V", "Y") == (Mark.TAIL, Mark.ARROW)


def test_pc_bk_reports_a_known_gap_in_conflict_with_the_oracle():
    graph = _dag(("X", "Y"), (("X", "Y"),))
    with pytest.raises(CIDomainError, match="known gap"):
        pc_with_background_knowledge(
            graph.topology.nodes, SeparationCIOracle(graph), gaps=[("X", "Y")],
        )


def test_snap_and_pc_bk_for_every_dag_on_a_fixed_four_vertex_order():
    from itertools import combinations, product

    from causal_graph_algorithms import BackgroundKnowledge, CPDAG, meek_closure, restrict_cpdag

    nodes = ("A", "B", "C", "D")
    pairs = tuple(combinations(nodes, 2))
    for choices in product((False, True), repeat=len(pairs)):
        edges = tuple(pair for pair, chosen in zip(pairs, choices) if chosen)
        graph = _dag(nodes, edges)
        cpdag = CPDAG.from_dag(graph)
        oracle = SeparationCIOracle(graph)
        for t in nodes:
            retained = snap_zero(nodes, oracle, targets=t).retained
            assert cpdag.topology.possible_ancestors_reflexive(t) <= set(retained)
            restrict_cpdag(cpdag, retained)  # A non-ancestral retained set is rejected here.
        known_arrows = edges[::2]
        known_edges = edges[1::2]
        known_gaps = tuple(pair for pair in pairs if pair not in edges)[::2]
        learned = pc_with_background_knowledge(
            nodes, oracle, required_arrows=known_arrows,
            adjacencies=known_edges, gaps=known_gaps,
        )
        expected = meek_closure(cpdag, knowledge=BackgroundKnowledge(required=known_arrows))
        assert learned.graph == expected
