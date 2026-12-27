from itertools import combinations, product

import pytest

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    DAG,
    DirectedBidirectedGraph,
    IdentificationDomainError,
)
from causal_graph_algorithms.linear.global_identifiability import (
    find_global_identifiability_obstruction,
)


def _assert_spanning_witness(graph, witness):
    vertices = set(witness.vertices)
    root = witness.root
    assert len(vertices) > 1 and root in vertices
    assert witness.vertices == tuple(v for v in graph.nodes if v in vertices)

    next_vertex = dict(witness.directed_tree)
    assert len(witness.directed_tree) == len(vertices) - 1
    assert set(next_vertex) == vertices - {root}
    assert set(witness.directed_tree) <= graph.directed
    assert set(next_vertex.values()) <= vertices
    for vertex in next_vertex:
        seen = set()
        while vertex != root:
            assert vertex not in seen
            seen.add(vertex)
            vertex = next_vertex[vertex]

    assert len(witness.bidirected_tree) == len(vertices) - 1
    assert set(witness.bidirected_tree) <= graph.bidirected
    reached = {root}
    remaining = set(witness.bidirected_tree)
    while remaining:
        next_edges = {(u, v) for u, v in remaining if (u in reached) != (v in reached)}
        assert next_edges
        reached.update(v for edge in next_edges for v in edge)
        remaining.difference_update(next_edges)
    assert reached == vertices


@pytest.mark.parametrize(("directed", "bidirected", "root", "vertices"), [
    # Drton, Foygel and Sullivant (2011), Fig. 1, Fig. 3 (left, right), and Fig. 4.
    (
        "V1 --> V2 --> V3 --> V4 --> V5",
        "V2 <-> V4; V3 <-> V5; V1 <-> V4; V1 <-> V5",
        "V5", ("V1", "V2", "V3", "V4", "V5"),
    ),
    (
        "V1 --> V3 --> V4; V2 --> V4",
        "V1 <-> V2; V2 <-> V3; V1 <-> V4",
        "V4", ("V1", "V3", "V4", "V2"),
    ),
    (
        "V1 --> V2 --> V3 --> V4",
        "V1 <-> V3; V2 <-> V4; V1 <-> V4",
        "V4", ("V1", "V2", "V3", "V4"),
    ),
    (
        "V1 --> V2 --> V3 --> V4; V5",
        "V1 <-> V3; V2 <-> V4; V1 <-> V4; V1 <-> V5",
        "V4", ("V1", "V2", "V3", "V4"),
    ),
])
def test_drton_foygel_sullivant_figures(directed, bidirected, root, vertices):
    graph = AcyclicDirectedBidirectedGraph.from_text(directed + "; " + bidirected)
    witness = find_global_identifiability_obstruction(graph)
    assert witness is not None
    assert witness.root == root
    assert witness.vertices == vertices
    _assert_spanning_witness(graph.topology, witness)


def test_iv_bow_obstructs_global_parameter_identifiability():
    graph = DirectedBidirectedGraph.from_text("Z --> X --> Y; X <-> Y")
    witness = find_global_identifiability_obstruction(graph)
    assert witness is not None
    assert witness.root == "Y"
    assert witness.vertices == ("X", "Y")
    assert witness.directed_tree == (("X", "Y"),)
    assert witness.bidirected_tree == (("X", "Y"),)


def test_tree_must_span_the_induced_subset():
    graph = AcyclicDirectedBidirectedGraph.from_text("A --> B; A <-> C; B <-> C")
    assert find_global_identifiability_obstruction(graph) is None


def test_simple_identifiable_models_and_domain():
    assert find_global_identifiability_obstruction(DAG.from_text("A --> B --> C")) is None
    graph = AcyclicDirectedBidirectedGraph.from_text("A --> B --> C; A <-> C")
    assert find_global_identifiability_obstruction(graph) is None
    with pytest.raises(IdentificationDomainError, match="acyclic"):
        find_global_identifiability_obstruction(
            DirectedBidirectedGraph.from_text("A --> B; B --> A")
        )


def _has_induced_obstruction(graph):
    # Direct Theorem 2 oracle. Enumerate A and check connectivity and convergence
    # inside G[A] by propagation, independently of the fixing implementation.
    for size in range(2, len(graph.nodes) + 1):
        for vertices in combinations(graph.nodes, size):
            allowed = set(vertices)
            connected = {vertices[0]}
            for _ in vertices:
                connected |= {
                    right if left in connected else left
                    for left, right in graph.bidirected
                    if left in allowed and right in allowed
                    and (left in connected or right in connected)
                }
            if connected != allowed:
                continue
            for root in vertices:
                converges = {root}
                for _ in vertices:
                    converges |= {
                        parent for parent, child in graph.directed
                        if parent in allowed and child in converges
                    }
                if converges == allowed:
                    return True
    return False


@pytest.mark.parametrize(("nodes", "edge_states"), [
    (("B", "C", "A"), (0, 1, 2, 3)),
    (("B", "C", "D", "A"), (0, 1, 2)),
])
def test_matches_induced_subgraph_oracle(nodes, edge_states):
    pairs = tuple(combinations(nodes, 2))
    for edge_state in product(edge_states, repeat=len(pairs)):
        graph = DirectedBidirectedGraph(
            nodes=nodes,
            directed=tuple(edge for edge, state in zip(pairs, edge_state) if state & 1),
            bidirected=tuple(edge for edge, state in zip(pairs, edge_state) if state & 2),
        )
        witness = find_global_identifiability_obstruction(graph)
        assert (witness is not None) == _has_induced_obstruction(graph)
        if witness is not None:
            _assert_spanning_witness(graph, witness)
