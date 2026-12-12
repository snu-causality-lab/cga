import pytest

from causal_graph_algorithms.cluster_dag import ClusterPartition, project_cluster_dag
from causal_graph_algorithms.cluster_lccloc import learn_lccloc
from causal_graph_algorithms.conditional_independence import CIDomainError, CIStatement
from causal_graph_algorithms.directed_bidirected import AcyclicDirectedBidirectedGraph
from causal_graph_algorithms.endpoint_marked import Mark
from causal_graph_algorithms.separation import m_separated_sets
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def _block_oracle(partition, graph_text):
    graph = (AcyclicDirectedBidirectedGraph.from_text(graph_text) if isinstance(graph_text, str)
             else graph_text)

    def expand(clusters):
        return {vertex for cluster in clusters for vertex in partition.members[cluster]}

    def test(statement):
        return m_separated_sets(
            graph, expand(statement.left), expand(statement.right), expand(statement.given)
        )

    return test


def test_figure_3_alpha_cluster_pag_skeleton_and_singleton_collider():
    partition = ClusterPartition({
        "A": ("a1",), "B": ("b1",), "C": ("c1",), "D": ("d1",),
        "E": ("e1", "e2", "e3", "e4"),
    })
    oracle = _block_oracle(
        partition,
        "a1 -> b1; b1 -> c1; b1 -> e1; b1 <-> e4; "
        "e2 -> e1; e3 -> e2; e3 -> d1; d1 -> c1",
    )

    result = learn_lccloc(partition, oracle)

    assert set(result.graph.edges) == {
        ("A", Mark.CIRCLE, "B", Mark.CIRCLE),
        ("A", Mark.CIRCLE, "E", Mark.CIRCLE),
        ("B", Mark.CIRCLE, "C", Mark.ARROW),
        ("B", Mark.CIRCLE, "E", Mark.CIRCLE),
        ("C", Mark.ARROW, "D", Mark.CIRCLE),
        ("D", Mark.CIRCLE, "E", Mark.CIRCLE),
    }
    assert result.separating_sets["A", "D"] == ()
    assert {(a.left, a.middle, a.right, a.kind) for a in result.independence_arcs} >= {
        ("A", "E", "D", "never_connecting"),
        ("B", "C", "D", "conditionally_connecting"),
    }


@pytest.mark.parametrize(("graph_text", "expected_separator", "expected_kind"), [
    ("x -> z1; z1 -> z2; z2 -> z3; z3 -> y", ("Z",), "marginally_connecting"),
    ("x -> z1; z1 <-> z2; z2 <-> z3; y -> z3", (), "conditionally_connecting"),
    ("x <-> z1; z1 <-> z2; z2 <-> z3; z3 <-> y; "
     "z1 -> x; z1 -> z2; z2 -> z3; z3 -> y", None, None),
    ("z1 -> x; z1 -> z2; z3 -> z2; z3 -> y", (), "never_connecting"),
])
def test_figure_5_cluster_patterns(graph_text, expected_separator, expected_kind):
    # Figure 5(a), (c), (e), and (f).
    partition = ClusterPartition({"X": ("x",), "Z": ("z1", "z2", "z3"), "Y": ("y",)})
    result = learn_lccloc(partition, _block_oracle(partition, graph_text))

    assert result.graph.edge("X", "Z") == (Mark.CIRCLE, Mark.CIRCLE)
    assert result.graph.edge("Z", "Y") == (Mark.CIRCLE, Mark.CIRCLE)
    assert result.separating_sets.get(("X", "Y")) == expected_separator
    if expected_kind is None:
        assert result.graph.edge("X", "Y") == (Mark.CIRCLE, Mark.CIRCLE)
        assert result.independence_arcs == ()
    else:
        assert result.graph.edge("X", "Y") is None
        arc, = result.independence_arcs
        assert (arc.left, arc.middle, arc.right, arc.kind) == ("X", "Z", "Y", expected_kind)


def test_different_minimal_separators_do_not_force_an_arc():
    # Section 2.1 and AR2–AR3 disagree across two valid minimal separating sets.
    for blocks, expected_first in (
        ({"A": ("a",), "B": ("b1", "b2"), "C": ("c",), "D": ("d",)}, ("B",)),
        ({"A": ("a",), "D": ("d",), "B": ("b1", "b2"), "C": ("c",)}, ("D",)),
    ):
        partition = ClusterPartition(blocks)
        oracle = _block_oracle(partition, "a -> b1; b1 -> d; d -> c; b2 -> c")
        assert not oracle(CIStatement("A", "C"))
        assert oracle(CIStatement("A", "C", ("B",)))
        assert oracle(CIStatement("A", "C", ("D",)))
        assert oracle(CIStatement("A", "C", ("B", "D")))

        result = learn_lccloc(partition, oracle)

        assert result.separating_sets["A", "C"] == expected_first
        assert result.ambiguous_triplets["A", "B", "C"] == {
            "marginally_connecting", "never_connecting",
        }
        assert not any((arc.left, arc.middle, arc.right) == ("A", "B", "C")
                       for arc in result.independence_arcs)


def test_minimum_cardinality_sepset_alone_cannot_resolve_an_arc():
    # D is a one-element separator, while {B,F} is a second inclusion-minimal separator.
    partition = ClusterPartition({
        "A": ("a",), "B": ("b1", "b2"), "C": ("c",), "D": ("d",), "F": ("f",),
    })
    oracle = _block_oracle(
        partition, "a -> b1; a -> f; b1 -> d; f -> d; d -> c; b2 -> c",
    )

    result = learn_lccloc(partition, oracle)

    assert result.separating_sets["A", "C"] == ("D",)
    assert result.ambiguous_triplets["A", "B", "C"] == {
        "marginally_connecting", "never_connecting",
    }


def test_singleton_center_opening_orients_arrowheads_with_mixed_size_endpoints():
    partition = ClusterPartition({"X": ("x", "x2"), "Z": ("z",), "Y": ("y", "y2")})
    oracle = _block_oracle(partition, "x -> z; z <-> y; x2; y2")

    result = learn_lccloc(partition, oracle)

    assert result.graph.edge("X", "Z") == (Mark.CIRCLE, Mark.ARROW)
    assert result.graph.edge("Y", "Z") == (Mark.CIRCLE, Mark.ARROW)
    assert result.oracle_queries == 6


def test_r1_premises_can_hold_when_singleton_center_is_not_an_ancestor():
    partition = ClusterPartition({
        "X": ("x",), "Z": ("z",), "Y": ("y",), "K": ("k1", "u", "v"), "W": ("w",),
    })
    micro = AcyclicDirectedBidirectedGraph.from_text(
        "x -> k1; k1 -> y; x <-> z; w -> z; z <-> u; u -> y; z -> v; v <-> y; w -> y"
    )
    assert set(project_cluster_dag(micro, partition).topology.directed) == {
        ("X", "K"), ("K", "Y"), ("W", "Z"), ("Z", "K"), ("W", "Y"),
    }
    assert micro.topology.directed_descendants_strict("z") == {"v"}

    result = learn_lccloc(partition, _block_oracle(partition, micro))

    assert result.graph.edge("X", "Z") == (Mark.CIRCLE, Mark.ARROW)
    assert result.graph.edge("X", "Y") is None
    assert result.separating_sets["X", "Y"] == ("Z", "K", "W")
    assert any((arc.left, arc.middle, arc.right, arc.kind) ==
               ("X", "Z", "Y", "marginally_connecting") for arc in result.independence_arcs)
    assert result.graph.edge("Z", "Y") == (Mark.CIRCLE, Mark.CIRCLE)


def test_lccloc_uses_no_duplicate_queries_and_fails_closed_on_budget_or_non_boolean():
    partition = ClusterPartition({"X": ("x",), "Z": ("z",), "Y": ("y",)})
    oracle = _block_oracle(partition, "x -> z; y -> z")
    seen = set()

    def counted(statement):
        assert statement not in seen
        seen.add(statement)
        return oracle(statement)

    assert learn_lccloc(partition, counted, max_queries=6).oracle_queries == len(seen) == 6
    with pytest.raises(SearchBudgetExceeded, match="max_queries=5"):
        learn_lccloc(partition, oracle, max_queries=5)
    with pytest.raises(CIDomainError, match="bool"):
        learn_lccloc(partition, lambda _: None)
