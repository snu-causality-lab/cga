import pytest

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    ClusterPartition,
    CyclicClusterDAG,
    DAG,
    GraphValidationError,
    SearchBudgetExceeded,
    check_cyclic_cluster_do_rule,
    cyclic_cluster_d_separated,
    cyclic_cluster_dag_is_compatible,
    project_cyclic_cluster_dag,
)


def test_projection_keeps_cycle_and_both_types_of_internal_edge() -> None:
    partition = ClusterPartition({"A": ("a1", "a2"), "B": "b"})
    micro = AcyclicDirectedBidirectedGraph.from_text("a1 -> b -> a2; a1 -> a2; a1 <-> a2; a2 <-> b")
    projected = project_cyclic_cluster_dag(micro, partition)
    assert projected.directed == {("A", "B"), ("B", "A"), ("A", "A")}
    assert projected.bidirected == {("A", "A"), ("A", "B")}
    assert cyclic_cluster_dag_is_compatible(micro, projected)
    assert projected == CyclicClusterDAG.from_edges(
        partition, directed=iter(projected.directed), bidirected=(("B", "A"), ("A", "A")),
    )
    without_internal_edges = AcyclicDirectedBidirectedGraph.from_text("a1 -> b -> a2; a2 <-> b")
    assert not cyclic_cluster_dag_is_compatible(without_internal_edges, projected)


@pytest.mark.parametrize("kind", ["directed", "bidirected"])
def test_singleton_cluster_cannot_have_an_internal_edge(kind: str) -> None:
    partition = ClusterPartition({"A": "a", "B": "b"})
    with pytest.raises(GraphValidationError, match="singleton"):
        CyclicClusterDAG.from_edges(partition, **{kind: [("A", "A")]})


def test_rejects_cycle_among_singletons_and_incomplete_partition() -> None:
    partition = ClusterPartition({"A": "a", "B": "b", "C": ("c1", "c2")})
    with pytest.raises(GraphValidationError, match="singleton"):
        CyclicClusterDAG.from_edges(partition, directed=[("A", "B"), ("B", "A")])
    with pytest.raises(GraphValidationError, match="cover"):
        project_cyclic_cluster_dag(DAG.from_text("a -> b"), partition)


def test_figure_2c_example_3_rule_2_blocks_an_infeasible_path() -> None:
    partition = ClusterPartition({"X": "x", "Y": "y", "A": "a", "B": ("b1", "b2", "b3"), "Z": "z"})
    graph = CyclicClusterDAG.from_edges(
        partition, directed=[("X", "A"), ("Y", "A"), ("Z", "A"), ("A", "B"), ("B", "Z")],
        bidirected=[("B", "Z")],
    )
    assert cyclic_cluster_d_separated(graph, "Y", "Z")
    assert check_cyclic_cluster_do_rule(graph, 2, outcomes="Y", exchange="Z")
    with pytest.raises(SearchBudgetExceeded, match="max_candidates=1"):
        check_cyclic_cluster_do_rule(graph, 2, outcomes="Y", exchange="Z", max_candidates=1)


def test_figure_4_cluster_size_two_loses_dependence() -> None:
    directed = [("A", "A"), ("A", "Y"), ("Y", "Z1"), ("Z1", "X"),
                ("X", "A"), ("A", "Z2"), ("Z2", "A")]
    for block, separates in [(("a1", "a2", "a3"), False), (("a1", "a2"), True)]:
        partition = ClusterPartition({"X": "x", "Y": "y", "Z1": "z1", "Z2": "z2", "A": block})
        graph = CyclicClusterDAG.from_edges(partition, directed=directed)
        assert cyclic_cluster_d_separated(graph, "X", "Y", given=("Z1", "Z2")) is separates
        assert check_cyclic_cluster_do_rule(
            graph, 1, outcomes="Y", exchange="X", conditioned_on=("Z1", "Z2"),
        ) is separates


def test_figure_8_collider_cannot_be_an_ancestor_of_z() -> None:
    partition = ClusterPartition({
        "X": ("x1", "x2"), "Y": ("y1", "y2"), "A": "a", "B": ("b1", "b2", "b3"), "Z": "z",
    })
    graph = CyclicClusterDAG.from_edges(
        partition, directed=[("X", "A"), ("Y", "A"), ("Z", "A"), ("A", "B"), ("B", "Z")],
        bidirected=[("B", "Z")],
    )
    assert cyclic_cluster_d_separated(graph, "X", "Y", given="Z")


def test_rule_3_ancestry_is_computed_after_cutting_incoming_intervention_edges() -> None:
    partition = ClusterPartition({"X": "x", "Y": "y", "W": "w", "Z": "z"})
    graph = project_cyclic_cluster_dag(DAG.from_text("y -> x -> w -> z"), partition)
    assert not check_cyclic_cluster_do_rule(graph, 3, outcomes="Y", exchange="X", conditioned_on="Z")
    assert check_cyclic_cluster_do_rule(
        graph, 3, outcomes="Y", exchange="X", interventions="W", conditioned_on="Z",
    )


def test_rule_2_preserves_bidirected_edges_and_rule_3_can_cut_them() -> None:
    partition = ClusterPartition({"X": "x", "Y": "y"})
    graph = CyclicClusterDAG.from_edges(partition, bidirected=[("X", "Y")])
    assert not check_cyclic_cluster_do_rule(graph, 2, outcomes="Y", exchange="X")
    assert check_cyclic_cluster_do_rule(graph, 3, outcomes="Y", exchange="X")


def test_rule_3_can_cut_only_some_members_of_a_cluster() -> None:
    partition = ClusterPartition({"X": ("x1", "x2"), "Y": "y", "Z": "z"})
    directed = [("X", "Z"), ("Z", "Y"), ("Y", "X")]
    graph = CyclicClusterDAG.from_edges(partition, directed=directed)
    assert check_cyclic_cluster_do_rule(graph, 3, outcomes="Y", exchange="X", conditioned_on="Z")
    confounded = CyclicClusterDAG.from_edges(partition, directed=directed, bidirected=[("X", "Y")])
    assert not check_cyclic_cluster_do_rule(confounded, 3, outcomes="Y", exchange="X", conditioned_on="Z")


def test_query_validation_and_budget_are_fail_closed() -> None:
    partition = ClusterPartition({"A": ("a1", "a2"), "B": "b"})
    graph = CyclicClusterDAG.from_edges(partition, directed=[("A", "B"), ("B", "A")])
    assert not cyclic_cluster_d_separated(graph, "A", "B", max_candidates=1)
    with pytest.raises(SearchBudgetExceeded, match="max_candidates=0"):
        cyclic_cluster_d_separated(graph, "A", "B", max_candidates=0)
    with pytest.raises(GraphValidationError, match="disjoint"):
        check_cyclic_cluster_do_rule(graph, 1, outcomes="A", exchange="B", conditioned_on="A")
    with pytest.raises(GraphValidationError, match="unknown"):
        cyclic_cluster_d_separated(graph, "a1", "B")
    with pytest.raises(GraphValidationError, match="rule"):
        check_cyclic_cluster_do_rule(graph, True, outcomes="A", exchange="B")
    acyclic = CyclicClusterDAG.from_edges(partition, directed=[("A", "A")])
    assert cyclic_cluster_d_separated(acyclic, "A", "B", max_candidates=1)
