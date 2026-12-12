from itertools import chain

import pytest

from causal_graph_algorithms.cluster_cloc import learn_cloc
from causal_graph_algorithms.cluster_dag import ClusterPartition, project_cluster_dag
from causal_graph_algorithms.conditional_independence import CIDomainError, CIOracle, CIStatement
from causal_graph_algorithms.directed_bidirected import DAG
from causal_graph_algorithms.endpoint_marked import Mark
from causal_graph_algorithms.separation import d_separated_sets
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def _oracle(partition: ClusterPartition, graph: DAG) -> CIOracle:
    def independent(statement: CIStatement) -> bool:
        return d_separated_sets(
            graph,
            chain.from_iterable(partition.members[c] for c in statement.left),
            chain.from_iterable(partition.members[c] for c in statement.right),
            chain.from_iterable(partition.members[c] for c in statement.given),
        )

    return independent


def test_figure_one_b_preserves_never_connecting_arc() -> None:
    partition = ClusterPartition({"X": "x", "Z": ("z1", "z2"), "Y": "y"})
    micro = DAG.from_text("z1 -> x; z2 -> y")

    result = learn_cloc(partition, _oracle(partition, micro))

    assert result.graph.edge("X", "Z") == (Mark.TAIL, Mark.TAIL)
    assert result.graph.edge("Z", "Y") == (Mark.TAIL, Mark.TAIL)
    assert result.graph.edge("X", "Y") is None
    assert result.separating_sets == {("X", "Y"): ()}
    assert [(arc.left, arc.middle, arc.right, arc.kind) for arc in result.independence_arcs] == [
        ("X", "Z", "Y", "never_connecting"),
    ]


def test_figure_one_e_distinguishes_collider_from_never_connecting_neighbors() -> None:
    partition = ClusterPartition({"X": "x", "Z": ("z1", "z2"), "Y": "y", "W": "w"})
    micro = DAG.from_text("x -> z1; y -> z1; w -> z2")

    result = learn_cloc(partition, _oracle(partition, micro))

    assert result.graph.edge("Z", "W") == (Mark.TAIL, Mark.TAIL)
    assert result.graph.edge("X", "Z") == result.graph.edge("Y", "Z") == (Mark.TAIL, Mark.TAIL)
    assert {(arc.left, arc.middle, arc.right): arc.kind for arc in result.independence_arcs} == {
        ("X", "Z", "Y"): "conditionally_connecting",
        ("X", "Z", "W"): "never_connecting",
        ("Y", "Z", "W"): "never_connecting",
    }
    assert {(c.source, c.target, c.rule, c.applied) for c in result.orientation_candidates} == {
        ("X", "Z", "R0", False), ("Y", "Z", "R0", False),
    }


def test_figure_four_a_certifies_singleton_collider_and_leaf_activation() -> None:
    partition = ClusterPartition({"X": "x", "Y": "y", "Z": ("z1", "z2", "z3"), "W": "w", "R": "r", "Q": "q"})
    micro = DAG.from_text("x -> z1; z1 -> z2; z3 -> y; z3 -> z2; z2 -> w; x -> r; y -> r; r -> q")

    result = learn_cloc(partition, _oracle(partition, micro))

    assert result.graph.edge("X", "R") == result.graph.edge("Y", "R") == (Mark.TAIL, Mark.ARROW)
    assert result.graph.edge("Z", "W") == (Mark.TAIL, Mark.ARROW)
    assert result.graph.edge("R", "Q") == (Mark.TAIL, Mark.ARROW)
    assert result.graph.edge("X", "Z") == result.graph.edge("Y", "Z") == (Mark.TAIL, Mark.TAIL)
    candidate, = (
        c for c in result.orientation_candidates if (c.source, c.target, c.rule) == ("Z", "W", "R5")
    )
    assert (candidate.arc.left, candidate.arc.middle, candidate.arc.right) == ("X", "Z", "Y")
    assert candidate.arc.kind == "never_connecting"
    assert candidate.added == ("W",)
    assert candidate.applied


def test_a_leaf_in_an_activation_set_must_change_the_ci_outcome_itself() -> None:
    partition = ClusterPartition({
        "X": "x", "Y": "y", "Z": ("z1", "z2", "z3", "z4"), "W": "w", "V": "v",
    })
    micro = DAG.from_text("x -> z1; z1 -> z2; y -> z3; z3 -> z2; z2 -> w; v -> z4")

    result = learn_cloc(partition, _oracle(partition, micro))

    assert result.graph.edge("Z", "W") == (Mark.TAIL, Mark.ARROW)
    assert result.graph.edge("Z", "V") == (Mark.TAIL, Mark.TAIL)
    assert any(
        (c.source, c.target, c.rule, c.added, c.applied) == ("Z", "V", "R5", ("W", "V"), False)
        for c in result.orientation_candidates
    )


def test_singleton_partition_reuses_standard_collider_and_meek_closure() -> None:
    partition = ClusterPartition({"X": "x", "Y": "y", "Z": "z", "W": "w"})
    micro = DAG.from_text("x -> z; y -> z; z -> w")

    result = learn_cloc(partition, _oracle(partition, micro))

    assert result.graph.edge("X", "Z") == result.graph.edge("Y", "Z") == (Mark.TAIL, Mark.ARROW)
    assert result.graph.edge("Z", "W") == (Mark.TAIL, Mark.ARROW)


def test_exact_oracle_budget_and_boolean_contract() -> None:
    partition = ClusterPartition({"B": "b", "A": "a", "C": "c"})
    calls = []

    def dependent(statement: CIStatement) -> bool:
        calls.append(statement)
        return False

    result = learn_cloc(partition, dependent, max_queries=6)
    assert result.oracle_queries == len(calls) == len(set(calls)) == 6
    assert len(result.graph.edges) == 3
    with pytest.raises(SearchBudgetExceeded, match="queries"):
        learn_cloc(partition, dependent, max_queries=5)
    with pytest.raises(CIDomainError, match="bool"):
        learn_cloc(partition, lambda statement: 1)  # type: ignore[arg-type]


def test_arc_uses_middle_cluster_and_the_selected_separator() -> None:
    partition = ClusterPartition({"X": "x", "Z": ("z1", "z2"), "Y": "y", "W": "w"})
    micro = DAG.from_text("w -> x; w -> y; x -> z1; y -> z2")
    oracle = _oracle(partition, micro)
    assert not oracle(CIStatement("X", "Y", "Z"))

    result = learn_cloc(partition, oracle)

    assert result.separating_sets["X", "Y"] == ("W",)
    arcs = {(arc.left, arc.middle, arc.right): arc.kind for arc in result.independence_arcs}
    assert arcs["X", "Z", "Y"] == "never_connecting"
    assert arcs["X", "W", "Y"] == "marginally_connecting"
    with pytest.raises(SearchBudgetExceeded, match="queries"):
        learn_cloc(partition, oracle, max_queries=result.oracle_queries - 1)


def test_r0_paper_inference_can_point_against_an_admissible_cluster_dag() -> None:
    partition = ClusterPartition({"X": "x", "Y": "y", "Z": ("z1", "z2", "z3", "z4"), "C": "c", "F": "f"})
    micro = DAG.from_text("x -> c; f -> c; f -> y; c -> z1; z2 -> y; x -> z3; f -> z4")
    oracle = _oracle(partition, micro)
    quotient = project_cluster_dag(micro, partition)

    assert ("Z", "Y") in quotient.topology.directed
    assert oracle(CIStatement("X", "Y"))
    assert not oracle(CIStatement("X", "Y", "Z"))
    result = learn_cloc(partition, oracle)
    assert any(
        (arc.left, arc.middle, arc.right, arc.kind)
        == ("X", "Z", "Y", "conditionally_connecting")
        for arc in result.independence_arcs
    )
    assert result.graph.edge("Z", "Y") == (Mark.TAIL, Mark.TAIL)
    assert any(
        (c.source, c.target, c.rule, c.applied) == ("Y", "Z", "R0", False)
        for c in result.orientation_candidates
    )


def test_r5_paper_witness_can_activate_a_collider_outside_the_triplet() -> None:
    partition = ClusterPartition({"X": "x", "Y": "y", "Z": ("z1", "z2", "z3"), "H": "h", "W": ("w1", "w2")})
    micro = DAG.from_text("x -> h; y -> h; h -> w1; w2 -> z3; x -> z1; y -> z2")
    oracle = _oracle(partition, micro)
    quotient = project_cluster_dag(micro, partition)

    assert ("W", "Z") in quotient.topology.directed
    assert oracle(CIStatement("X", "Y"))
    assert oracle(CIStatement("X", "Y", "Z"))
    assert not oracle(CIStatement("X", "Y", "W"))
    assert oracle(CIStatement("X", "W", "H"))
    assert oracle(CIStatement("Y", "W", "H"))
    result = learn_cloc(partition, oracle)
    assert result.separating_sets["X", "W"] == result.separating_sets["Y", "W"] == ("H",)
    assert result.graph.edge("X", "W") is result.graph.edge("Y", "W") is None
    assert result.graph.edge("W", "Z") == (Mark.TAIL, Mark.TAIL)
    assert any(
        (c.source, c.target, c.rule, c.added, c.applied) == ("Z", "W", "R5", ("W",), False)
        for c in result.orientation_candidates
    )
