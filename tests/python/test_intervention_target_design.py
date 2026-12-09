from fractions import Fraction
from itertools import combinations, product

import pytest

from causal_graph_algorithms import (
    CPDAG,
    EndpointMarkedGraph,
    GraphValidationError,
    Mark,
    PDAG,
    find_minimum_cost_skeleton_design,
    minimum_cpdag_intervention_targets,
    unseparated_skeleton_edges,
)


def test_hauser_buhlmann_figure_4_is_separated_by_two_fixed_targets():
    nodes = ("1", "2", "3", "4", "5")
    lines = (("1", "2"), *combinations(nodes[1:], 2))
    graph = CPDAG.from_graph(EndpointMarkedGraph(
        nodes=nodes, edges=((a, Mark.TAIL, b, Mark.TAIL) for a, b in lines),
    ))
    targets = minimum_cpdag_intervention_targets(graph)
    assert len(targets) == 2
    assert unseparated_skeleton_edges(graph, targets=targets) == ()
    # The four-clique needs four distinct membership patterns.
    assert len({tuple(v in target for target in targets) for v in nodes[1:]}) == 4
    for assignment in product((False, True), repeat=len(nodes)):
        membership = dict(zip(nodes, assignment))
        assert any(membership[a] == membership[b] for a, b in lines)


def test_cpdag_design_skips_compelled_arrows_and_isolated_vertices():
    topology = EndpointMarkedGraph.from_text("a --> c; b --> c; d --- e; f")
    graph = CPDAG.from_graph(topology)
    targets = minimum_cpdag_intervention_targets(graph)
    assert len(targets) == 1
    assert set(targets[0]) in ({"d"}, {"e"})
    compelled_only = CPDAG.from_graph(EndpointMarkedGraph.from_text("a --> c; b --> c"))
    assert minimum_cpdag_intervention_targets(compelled_only) == ()


def test_kocaoglu_weighted_path_prefers_both_cheap_endpoints():
    graph = EndpointMarkedGraph.from_text("a --- b; b --- c")
    result = find_minimum_cost_skeleton_design(graph, costs={"b": 3})
    assert result.targets == (("a", "c"),)
    assert result.total_cost == 2


@pytest.mark.parametrize("costs", [
    {}, {"U1": 3, "U2": Fraction(1, 3), "U3": 0},
    {"U1": 0, "U2": 0, "U3": 0, "U4": 0, "U5": 0},
])
def test_kocaoglu_figure_1_matches_literal_vertex_cover_oracle(costs):
    topology = EndpointMarkedGraph.from_text(
        "U1 --- U2; U1 --- U3; U1 --- U4; U1 --- U5; "
        "U2 --- U3; U2 --- U5; U3 --- U4"
    )
    edges = [(a, b) for a, _, b, _ in topology.edges]
    weights = {v: Fraction(costs.get(v, 1)) for v in topology.nodes}
    optimum = min(
        sum(weights[v] for v in subset)
        for size in range(len(topology.nodes) + 1)
        for subset in combinations(topology.nodes, size)
        if all(a in subset or b in subset for a, b in edges)
    )
    result = find_minimum_cost_skeleton_design(topology, costs=costs)
    assert unseparated_skeleton_edges(PDAG(topology), targets=result.targets) == ()
    assert result.total_cost == optimum
    assert result.total_cost == sum(weights[v] for target in result.targets for v in target)


def test_skeleton_design_rejects_nonchordal_edges_and_negative_weights():
    cycle = EndpointMarkedGraph.from_text("a --- b; b --- c; c --- d; d --- a")
    with pytest.raises(GraphValidationError, match="chordal"):
        find_minimum_cost_skeleton_design(cycle)
    line = EndpointMarkedGraph.from_text("a --- b")
    with pytest.raises(GraphValidationError, match="nonnegative"):
        find_minimum_cost_skeleton_design(line, costs={"b": -1})
    with pytest.raises(GraphValidationError, match="undirected"):
        find_minimum_cost_skeleton_design(EndpointMarkedGraph.from_text("a --> b"))
