import pytest

from causal_graph_algorithms import (
    CPDAG,
    DAG,
    DirectedBidirectedGraph,
    EndpointMarkedGraph,
    PDAGDomainError,
    induced_subgraph,
    restrict_cpdag,
)


def test_possibly_ancestral_restriction_agrees_with_restricted_dag():
    dag = DAG(DirectedBidirectedGraph(
        nodes=("X", "Z", "M", "D"),
        directed=(("X", "M"), ("Z", "M"), ("M", "D")),
    ))
    graph = CPDAG.from_dag(dag)
    for retained in [("X", "Z"), ("X", "Z", "M"), dag.topology.nodes, ()]:
        result = restrict_cpdag(graph, retained)
        assert result == CPDAG.from_dag(induced_subgraph(dag, retained))


def test_cpdag_restriction_preserves_reversible_edges_of_an_entire_component():
    topology = EndpointMarkedGraph.from_text("A --- B; B --- C; D --- E")
    graph = CPDAG.from_graph(topology)
    result = restrict_cpdag(graph, ("A", "B", "C"))
    assert result.topology == EndpointMarkedGraph.from_text("A --- B; B --- C")


def test_cpdag_restriction_rejects_missing_compelled_parent_or_reversible_neighbor():
    collider = CPDAG.from_graph(EndpointMarkedGraph.from_text("X --> M; Z --> M"))
    with pytest.raises(PDAGDomainError, match="possibly ancestral"):
        restrict_cpdag(collider, ("X", "M"))
    reversible = CPDAG.from_graph(EndpointMarkedGraph.from_text("X --- Y"))
    with pytest.raises(PDAGDomainError, match="possibly ancestral"):
        restrict_cpdag(reversible, "X")
