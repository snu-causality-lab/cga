import pytest

from causal_graph_algorithms.cluster_dag import (
    ClusterDAG,
    ClusterPartition,
    cluster_ci_oracle,
    cluster_dag_is_compatible,
    cluster_m_separated,
    identify_cluster_causal_effect,
    project_cluster_dag,
)
from causal_graph_algorithms.conditional_independence import CIDomainError, CIStatement
from causal_graph_algorithms.directed_bidirected import AcyclicDirectedBidirectedGraph, DAG
from causal_graph_algorithms.errors import GraphValidationError
from causal_graph_algorithms.identification import IdentifiedEffect, NonIdentifiedEffect
from causal_graph_algorithms.separation import d_separated_sets


def test_cluster_ci_adapter_expands_all_roles_and_rejects_unknown_clusters() -> None:
    partition = ClusterPartition({"X": ("x1", "x2"), "M": ("m1", "m2"), "Y": "y"})
    queries: list[CIStatement] = []

    def micro_oracle(statement: CIStatement) -> bool:
        queries.append(statement)
        return True

    oracle = cluster_ci_oracle(partition, micro_oracle)
    assert oracle(CIStatement("X", "Y", "M"))
    assert queries == [CIStatement(("x1", "x2"), "y", ("m1", "m2"))]
    with pytest.raises(CIDomainError, match="outside its scope"):
        oracle(CIStatement("x1", "Y"))
    assert len(queries) == 1


def test_partition_retains_order_and_rejects_ambiguous_membership() -> None:
    supplied = {"Z": ["A", "B"], "X": ["treatment"], "Y": ["outcome"]}
    partition = ClusterPartition(supplied)
    supplied["Z"].append("late")
    assert partition.clusters == ("Z", "X", "Y")
    assert partition.vertices == ("A", "B", "treatment", "outcome")
    assert partition.members["Z"] == ("A", "B")
    assert partition.blocks == (("Z", ("A", "B")), ("X", ("treatment",)), ("Y", ("outcome",)))
    assert partition.cluster_of("B") == "Z"
    with pytest.raises(GraphValidationError, match="unknown"):
        partition.cluster_of("late")
    for invalid in ({"Z": []}, {"": ["A"]}, {"Z": ["A", "A"]}, {"X": ["A"], "Y": ["A"]}):
        with pytest.raises(GraphValidationError):
            ClusterPartition(invalid)


def test_projection_requires_exact_cross_cluster_edges_including_bows() -> None:
    partition = ClusterPartition({"B": ("b1", "b2"), "A": ("a1", "a2")})
    micro = AcyclicDirectedBidirectedGraph.from_text(
        "a1 -> a2; a1 -> b1; a2 -> b1; a1 <-> a2; a2 <-> b2",
    )
    cluster = project_cluster_dag(micro, partition)
    assert cluster.partition is partition
    assert cluster.topology.nodes == ("B", "A")
    assert cluster.topology.directed == {("A", "B")}
    assert cluster.topology.bidirected == {("B", "A")}
    assert cluster == ClusterDAG.from_edges(partition, directed=(("A", "B"),), bidirected=(("A", "B"),))
    assert cluster_dag_is_compatible(micro, cluster)
    no_bow = ClusterDAG.from_edges(partition, directed=(("A", "B"),))
    assert not cluster_dag_is_compatible(micro, no_bow)
    assert not cluster_dag_is_compatible(DAG.from_text("a1 -> b1"), cluster)
    with pytest.raises(GraphValidationError, match="partition"):
        project_cluster_dag(micro, ClusterPartition({"A": ("a1", "a2"), "B": ("b1",)}))
    with pytest.raises(GraphValidationError, match="partition"):
        ClusterDAG(partition, AcyclicDirectedBidirectedGraph.from_text("X -> Y"))


def test_figure_one_frontdoor_nonidentifiable_and_inadmissible_partitions() -> None:
    # Anand et al. (AAAI 2023), Figure 1(a) and the figure caption.
    micro = AcyclicDirectedBidirectedGraph.from_text(
        "D -> X; X -> S; S -> Y; A -> C; A -> Y; B -> C; C -> Y; D <-> C; B <-> X; C <-> Y",
    )
    frontdoor = ClusterPartition({"X": ("X",), "S": ("S",), "Y": ("Y",), "Z": ("A", "B", "C", "D")})
    frontdoor_graph = project_cluster_dag(micro, frontdoor)
    assert frontdoor_graph.topology.directed == {("X", "S"), ("S", "Y"), ("Z", "X"), ("Z", "Y")}
    assert frontdoor_graph.topology.bidirected == {("X", "Z"), ("Y", "Z")}
    assert cluster_m_separated(frontdoor_graph, "S", "Z", given="X")
    assert not cluster_m_separated(frontdoor_graph, "S", "Z")
    assert isinstance(
        identify_cluster_causal_effect(frontdoor_graph, outcomes="Y", interventions="X"),
        IdentifiedEffect,
    )

    # The paragraph following Theorem 6 gives overlapping sets for panel (c).
    # The caption and the arrows use disjoint W={S,B}, Z={A,C}, and D={D}.
    blocked = ClusterPartition({"D": ("D",), "X": ("X",), "Y": ("Y",), "W": ("S", "B"), "Z": ("A", "C")})
    blocked_graph = project_cluster_dag(micro, blocked)
    assert blocked_graph.topology.directed == {("D", "X"), ("X", "W"), ("W", "Y"), ("W", "Z"), ("Z", "Y")}
    assert blocked_graph.topology.bidirected == {("D", "Z"), ("X", "W"), ("Y", "Z")}
    assert isinstance(
        identify_cluster_causal_effect(blocked_graph, outcomes="Y", interventions="X"),
        NonIdentifiedEffect,
    )
    inadmissible = ClusterPartition({"X": ("X",), "Y": ("Y",), "W": ("S", "B"), "Z": ("A", "C", "D")})
    with pytest.raises(GraphValidationError, match="cycle"):
        project_cluster_dag(micro, inadmissible)


def test_figure_four_clustering_can_lose_identification() -> None:
    micro = AcyclicDirectedBidirectedGraph.from_text(
        "X1 -> X2; X2 -> Y1; Y1 -> Y2; Z1 -> Y1; Z2 -> X2; X1 <-> Z1; Z2 <-> Y2; Y1 <-> Y2",
    )
    coarse = ClusterPartition({"X": ("X1", "X2"), "Y": ("Y1", "Y2"), "Z": ("Z1", "Z2")})
    fine = ClusterPartition({"X": ("X1", "X2"), "Y": ("Y1", "Y2"), "Z1": ("Z1",), "Z2": ("Z2",)})
    assert isinstance(
        identify_cluster_causal_effect(project_cluster_dag(micro, coarse), outcomes="Y", interventions="X"),
        NonIdentifiedEffect,
    )
    assert isinstance(
        identify_cluster_causal_effect(project_cluster_dag(micro, fine), outcomes="Y", interventions="X"),
        IdentifiedEffect,
    )
    with pytest.raises(GraphValidationError, match="unknown vertex"):
        identify_cluster_causal_effect(project_cluster_dag(micro, fine), outcomes="Y", interventions="X1")


def test_macro_separation_need_not_reflect_every_micro_independence() -> None:
    # A -> M <- C at the cluster level can be d-connected given M, although
    # this representative sends both edges into distinct microvertices.
    partition = ClusterPartition({"A": ("a",), "M": ("m1", "m2"), "C": ("c",)})
    cluster = ClusterDAG.from_edges(partition, directed=(("A", "M"), ("C", "M")))
    independent = DAG.from_text("a -> m1; c -> m2")
    dependent = DAG.from_text("a -> m1; c -> m1; m1 -> m2")
    assert cluster_dag_is_compatible(independent, cluster)
    assert cluster_dag_is_compatible(dependent, cluster)
    assert not cluster_m_separated(cluster, "A", "C", given="M")
    assert cluster_m_separated(cluster, "A", "C")
    assert d_separated_sets(independent, "a", "c", given=("m1", "m2"))
    assert not d_separated_sets(dependent, "a", "c", given=("m1", "m2"))
