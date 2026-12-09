from itertools import permutations

import pytest

from causal_graph_algorithms import (
    ChainGraph,
    DAG,
    DirectedBidirectedGraph,
    EndpointMarkedGraph,
    GraphValidationError,
    SeparationDomainError,
    amp_p_separated,
    amp_p_separated_sets,
    d_separated,
)


@pytest.mark.parametrize(
    "edges,left,right,given,separated",
    [
        ("A --> B; B --- C", "A", "C", (), True),
        ("A --> B; B --- C", "A", "C", ("B",), False),
        ("A --- B; B --- C; D --> B", "A", "C", ("B",), False),
        ("A --- B; B --- C; D --> B", "A", "C", ("B", "D"), True),
        ("A --> B; B --- C; D --> C", "A", "D", (), True),
        ("A --> B; B --- C; D --> C", "A", "D", ("B",), True),
        ("A --> B; B --- C; D --> C", "A", "D", ("B", "C"), False),
        ("A --> B; B --- C; B --- E; C --> D; E --> D", "A", "D", (), True),
    ],
)
def test_ocs_chain_graph_comparison_cases(edges, left, right, given, separated):
    graph = ChainGraph.from_graph(EndpointMarkedGraph.from_text(edges))
    assert amp_p_separated(graph, left, right, given) is separated
    assert amp_p_separated(graph, right, left, given) is separated


def test_head_no_tail_requires_directed_ancestry_to_conditioning():
    graph = ChainGraph.from_graph(EndpointMarkedGraph.from_text(
        "A --> B; B --- C; B --- D; B --> E"
    ))
    assert amp_p_separated(graph, "A", "C", "D")
    assert not amp_p_separated(graph, "A", "C", "E")


def test_amp_agrees_with_d_separation_on_a_dag():
    arrows = (("A", "B"), ("C", "B"), ("B", "D"))
    dag = DAG.from_graph(DirectedBidirectedGraph(nodes=("A", "B", "C", "D"), directed=arrows))
    graph = ChainGraph.from_graph(EndpointMarkedGraph.from_text("A --> B; C --> B; B --> D"))
    for left, right in permutations(dag.topology.nodes, 2):
        remaining = tuple(v for v in dag.topology.nodes if v not in (left, right))
        for given in ((), (remaining[0],), (remaining[1],), remaining):
            assert amp_p_separated(graph, left, right, given) == d_separated(dag, left, right, given)


def test_set_query_and_invalid_vertex_roles():
    topology = EndpointMarkedGraph.from_text("A --> B; B --- C; C --- D; E --> D")
    graph = ChainGraph.from_graph(topology)
    assert amp_p_separated_sets(graph, ("A", "E"), ("C",), ())
    assert not amp_p_separated_sets(graph, ("A", "E"), ("C",), ("B",))
    with pytest.raises(SeparationDomainError, match="nonempty"):
        amp_p_separated_sets(graph, (), ("C",))
    with pytest.raises(SeparationDomainError, match="disjoint"):
        amp_p_separated_sets(graph, ("A",), ("C",), ("C",))
    with pytest.raises(GraphValidationError, match="unknown"):
        amp_p_separated(graph, "A", "missing")
    with pytest.raises(SeparationDomainError, match="chain graph"):
        amp_p_separated(topology, "A", "C")
