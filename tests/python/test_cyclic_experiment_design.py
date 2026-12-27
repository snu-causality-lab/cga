"""Mokhtarian et al. (JMLR 2023), Algorithms 1–2 and Figure 5."""

from itertools import combinations

import pytest

from causal_graph_algorithms import (
    CIDomainError,
    CIStatement,
    DirectedBidirectedGraph,
    EndpointMarkedGraph,
    GraphValidationError,
    Mark,
    sigma_separated_sets,
)
from causal_graph_algorithms.cyclic_experiment_design import (
    learn_cyclic_graph,
    learn_cyclic_reachability,
    plan_colored_interventions,
    plan_lifted_interventions,
)


def _undirected(nodes, pairs):
    return EndpointMarkedGraph(
        nodes=nodes, edges=((a, Mark.TAIL, b, Mark.TAIL) for a, b in pairs)
    )


def _graph_oracle(graph):
    regimes = {}

    def independent(targets, statement):
        if targets not in regimes:
            regimes[targets] = DirectedBidirectedGraph(
                nodes=graph.nodes, directed=((a, b) for a, b in graph.directed if b not in targets)
            )
        return sigma_separated_sets(
            regimes[targets], statement.left, statement.right, statement.given
        )

    return independent


def test_mokhtarian_figure_5_two_stages():
    # Figure 5(a) has three directed four-cycles and six arrows between them.
    components = tuple(tuple(f"{letter}{i}" for i in range(1, 5)) for letter in "XYZ")
    nodes = tuple(vertex for group in components for vertex in group)
    within = [(group[i], group[(i + 1) % 4]) for group in components for i in range(4)]
    between = [
        ("X2", "Y2"), ("X3", "Y3"), ("X4", "Y4"),
        ("Y1", "Z1"), ("Y2", "Z2"), ("Y4", "Z4"),
    ]
    truth = DirectedBidirectedGraph(nodes=nodes, directed=within + between)
    # Figure 5(b) includes the virtual adjacencies drawn in red.
    virtual = [
        ("X2", "Y1"), ("X3", "Y2"), ("X4", "Y3"),
        ("Y2", "Z1"), ("Y1", "Z4"), ("Y4", "Z3"),
    ]
    supergraph = _undirected(nodes, within + between + virtual)
    color_classes = [
        ("X2", "X4", "Z2", "Z4"), ("X1", "X3", "Z1", "Z3"),
        ("Y1", "Y3"), ("Y2", "Y4"),
    ]
    coloring = {v: i for i, group in enumerate(color_classes, 1) for v in group}
    targets = plan_colored_interventions(supergraph, coloring=coloring)
    assert set(targets) == {
        ("X1", "X3", "Y1", "Y3", "Z1", "Z3"), ("X2", "X4", "Y2", "Y4", "Z2", "Z4"),
        ("X1", "X3", "Y2", "Y4", "Z1", "Z3"), ("X2", "X4", "Y1", "Y3", "Z2", "Z4"),
    }
    oracle = _graph_oracle(truth)
    stage_one = learn_cyclic_reachability(supergraph, targets, oracle)
    assert stage_one.components == components
    # In both regimes targeting X2, X4 is also targeted and its incoming arrow is
    # cut. Example 6 lists X1 and Y1 as out-neighbors of X2; neither is reachable.
    assert stage_one.reachability_graph.directed_children("X2") == {"X3", "Y2"}
    assert stage_one.reachability_graph == truth
    assert stage_one.reachability_graph.directed_descendants_reflexive("X2") == set(nodes)
    lifted = plan_lifted_interventions(stage_one)
    assert lifted == (
        ("X2", "X3", "X4", "Y2", "Y3", "Y4", "Z2", "Z3", "Z4"),
        ("X1", "X3", "X4", "Y1", "Y3", "Y4", "Z1", "Z3", "Z4"),
        ("X1", "X2", "X4", "Y1", "Y2", "Y4", "Z1", "Z2", "Z4"),
        ("X1", "X2", "X3", "Y1", "Y2", "Y3", "Z1", "Z2", "Z3"),
    )
    assert learn_cyclic_graph(stage_one, lifted, oracle) == truth

    # Separate singleton experiments on all vertices yield Figure 5(c)'s
    # additional descendant edges, unlike the colored batch in Example 5.
    singleton = learn_cyclic_reachability(supergraph, ((v,) for v in nodes), oracle)
    assert singleton.reachability_graph.directed == (
        truth.directed | {(b, a) for a, b in within} | set(virtual)
    )


def test_acyclic_reachability_does_not_make_a_supergraph_exact():
    nodes = ("A", "B", "C")
    supergraph = _undirected(nodes, combinations(nodes, 2))
    truth = DirectedBidirectedGraph(nodes=nodes, directed=(("A", "B"), ("B", "C")))
    oracle = _graph_oracle(truth)
    stage_one = learn_cyclic_reachability(
        supergraph, plan_colored_interventions(supergraph), oracle
    )
    assert stage_one.components == (("A",), ("B",), ("C",))
    assert stage_one.reachability_graph.directed == {
        ("A", "B"), ("B", "C"), ("A", "C")
    }
    assert plan_lifted_interventions(stage_one) == ((),)
    assert learn_cyclic_graph(stage_one, ((),), oracle) == truth


def test_lifted_batches_support_unequal_component_sizes():
    nodes = ("A", "B", "C", "D")
    truth = DirectedBidirectedGraph(
        nodes=nodes, directed=(("A", "B"), ("B", "A"), ("B", "C"), ("C", "D"))
    )
    supergraph = _undirected(nodes, (("A", "B"), ("B", "C"), ("C", "D")))
    oracle = _graph_oracle(truth)
    stage_one = learn_cyclic_reachability(supergraph, (("A", "C"), ("B", "D")), oracle)
    assert stage_one.components == (("A", "B"), ("C",), ("D",))
    lifted = plan_lifted_interventions(stage_one)
    assert lifted == (("B",), ("A",))
    assert learn_cyclic_graph(stage_one, lifted, oracle) == truth


def test_rejects_invalid_coloring_batches_and_oracle_answers():
    supergraph = _undirected(("A", "B"), (("A", "B"),))
    with pytest.raises(GraphValidationError, match="adjacent"):
        plan_colored_interventions(supergraph, coloring={"A": 1, "B": 1})
    with pytest.raises(GraphValidationError, match="exactly"):
        plan_colored_interventions(supergraph, coloring={"A": 1})
    with pytest.raises(GraphValidationError, match="undirected"):
        plan_colored_interventions(EndpointMarkedGraph.from_text("A --> B"))
    with pytest.raises(GraphValidationError, match="both orders"):
        learn_cyclic_reachability(supergraph, (("A",),), lambda *_: True)

    def invalid_oracle(_targets, statement):
        assert isinstance(statement, CIStatement)
        return 1

    with pytest.raises(CIDomainError, match="bool"):
        learn_cyclic_reachability(supergraph, (("A",), ("B",)), invalid_oracle)
    stage_one = learn_cyclic_reachability(supergraph, (("A",), ("B",)), lambda *_: False)
    with pytest.raises(GraphValidationError, match="lifted"):
        learn_cyclic_graph(stage_one, ((), ("A", "B")), lambda *_: True)
