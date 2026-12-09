import pytest

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    DirectedBidirectedGraph,
    GraphValidationError,
    SeparationDomainError,
    m_separated,
    sigma_separated,
    sigma_separated_sets,
)


def test_conditioned_noncollider_keeps_only_tails_within_its_component():
    graph = DirectedBidirectedGraph(
        nodes=("X", "A", "B", "Y", "Z"),
        directed=(("X", "A"), ("A", "B"), ("B", "A"), ("A", "Y")),
    )
    assert not sigma_separated(graph, "X", "B", given=("A",))
    assert not sigma_separated(graph, "B", "X", given=("A",))
    assert sigma_separated(graph, "X", "Y", given=("A",))
    assert sigma_separated(graph, "Y", "X", given=("A",))
    assert not sigma_separated_sets(graph, ("X", "Z"), ("B", "Y"), given=("A",))
    assert sigma_separated_sets(graph, ("X", "Z"), ("Y",), given=("A",))


def test_bidirected_incidence_does_not_join_directed_components():
    graph = DirectedBidirectedGraph(
        nodes=("X", "A", "B", "C"),
        directed=(("X", "A"), ("A", "B")),
        bidirected=(("B", "C"), ("C", "A")),
    )
    assert sigma_separated(graph, "X", "B", given=("A",))


def test_bow_edges_remain_distinct_and_agree_with_acyclic_m_separation():
    graph = DirectedBidirectedGraph(
        nodes=("X", "A", "B"),
        directed=(("X", "A"), ("A", "B")),
        bidirected=(("A", "B"),),
    )
    admg = AcyclicDirectedBidirectedGraph.from_graph(graph)
    for given in ((), ("A",)):
        assert not sigma_separated(graph, "X", "B", given)
        assert sigma_separated(graph, "X", "B", given) == m_separated(admg, "X", "B", given)


def test_revisiting_vertices_does_not_open_a_collider_without_conditioning():
    graph = DirectedBidirectedGraph(
        nodes=("X", "V", "W", "Y"),
        directed=(("V", "W"), ("W", "V")),
        bidirected=(("X", "V"), ("V", "Y")),
    )
    assert sigma_separated(graph, "X", "Y")
    assert not sigma_separated(graph, "X", "Y", given=("V",))


def test_mooij_claassen_figure_2_and_its_two_acyclifications():
    # First three panels in the paper. The same queries appear in the OCS
    # Lean companion, with vertex indices shifted by one.
    nodes = tuple(f"X{i}" for i in range(1, 11))

    def graph(*, directed, bidirected):
        return DirectedBidirectedGraph(
            nodes=nodes,
            directed=((nodes[u - 1], nodes[v - 1]) for u, v in directed),
            bidirected=((nodes[u - 1], nodes[v - 1]) for u, v in bidirected),
        )

    cyclic = graph(
        directed=((10, 1), (8, 2), (9, 2), (2, 4), (3, 4), (4, 6), (6, 5), (5, 3), (6, 7)),
        bidirected=((1, 3),),
    )
    external = ((10, 1), (8, 2), (9, 2), (2, 3), (2, 4), (2, 5), (2, 6), (6, 7))
    bidirected = ((1, 3), (1, 4), (1, 5), (1, 6))
    internal = ((3, 4), (3, 5), (3, 6), (4, 5), (4, 6), (5, 6))
    acyclic_panels = (
        AcyclicDirectedBidirectedGraph.from_graph(
            graph(directed=external, bidirected=bidirected + internal)
        ),
        AcyclicDirectedBidirectedGraph.from_graph(
            graph(directed=external + internal, bidirected=bidirected)
        ),
    )
    queries = (
        ("X8", "X9", (), True),
        ("X8", "X9", ("X2",), False),
        ("X8", "X9", ("X7",), False),
        ("X8", "X7", ("X2",), True),
        ("X8", "X7", ("X4",), False),
        ("X8", "X7", ("X6",), True),
        ("X10", "X7", (), True),
        ("X10", "X7", ("X1",), False),
        ("X1", "X2", (), True),
        ("X1", "X2", ("X3",), False),
        ("X1", "X6", ("X3", "X4", "X5"), False),
    )
    for left, right, given, expected in queries:
        assert sigma_separated(cyclic, left, right, given) == expected
        for panel in acyclic_panels:
            assert m_separated(panel, left, right, given) == expected
            assert sigma_separated(panel.topology, left, right, given) == expected


def test_sigma_requires_disjoint_nonempty_sets_of_known_vertices():
    graph = DirectedBidirectedGraph(nodes=("X", "Y"), directed=(("X", "Y"),))
    with pytest.raises(SeparationDomainError, match="nonempty"):
        sigma_separated_sets(graph, (), ("Y",))
    with pytest.raises(SeparationDomainError, match="pairwise disjoint"):
        sigma_separated_sets(graph, ("X",), ("Y",), given=("Y",))
    with pytest.raises(SeparationDomainError, match="pairwise disjoint"):
        sigma_separated(graph, "X", "X")
    with pytest.raises(GraphValidationError, match="unknown"):
        sigma_separated(graph, "X", "Z")
    with pytest.raises(SeparationDomainError, match="directed-bidirected"):
        sigma_separated(AcyclicDirectedBidirectedGraph.from_graph(graph), "X", "Y")
