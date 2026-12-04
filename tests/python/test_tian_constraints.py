from fractions import Fraction
from itertools import combinations, product

import pytest

from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, DAG, IdentificationDomainError
from causal_graph_algorithms.tian_constraints import (
    TianConstraintBudgetExceeded,
    enumerate_tian_constraints,
)

from .id_oracles import (
    TinyADMG,
    evaluate_probability_expression,
    exact_binary_interventional_probability,
    exact_binary_observational_distribution,
)


def test_figure_1_verma_constraint_and_added_parent():
    # Figure 1(a) and Eq. (1) are the inputs to OCS's verma_constraint.
    nodes = ("A", "B", "C", "D")
    edges = frozenset({(0, 1), (1, 2), (2, 3)})
    hidden = frozenset({(1, 3)})
    graph_text = "A -> B -> C -> D; B <-> D"
    graph = AcyclicDirectedBidirectedGraph.from_text(graph_text)
    [verma] = [
        row for row in enumerate_tian_constraints(graph)
        if row.stage == "marginal" and row.kernel_vertices == ("D",)
    ]
    assert verma.invariant_in == ("A",)
    assert verma.expression.free_variables == {"A", "C", "D"}

    model = TinyADMG((0, 1, 2, 3), edges, hidden)
    observed = exact_binary_observational_distribution(model, variant=0)
    for a, c, d in product((0, 1), repeat=3):
        actual = evaluate_probability_expression(
            verma.expression, table=observed, node_labels=nodes,
            environment={"A": a, "C": c, "D": d},
        )
        expected = exact_binary_interventional_probability(
            model, outcomes=(3,), interventions=(0, 2), values={0: a, 2: c, 3: d}, variant=0,
        )
        assert actual == expected

    # Figure 1(b) adds A -> D. The same functional can now depend on A.
    extended = AcyclicDirectedBidirectedGraph.from_text(graph_text + "; A -> D")
    assert not any(
        row.kernel_vertices == ("D",) and "A" in row.invariant_in
        for row in enumerate_tian_constraints(extended)
    )
    extended_law = exact_binary_observational_distribution(
        TinyADMG(model.nodes, edges | {(0, 3)}, hidden), variant=0,
    )
    values = [
        evaluate_probability_expression(
            verma.expression, table=extended_law, node_labels=nodes,
            environment={"A": a, "C": 0, "D": 1},
        )
        for a in (0, 1)
    ]
    assert values[0] != values[1]


def test_figure_3_verma_constraint_matches_the_finite_observed_law():
    graph = AcyclicDirectedBidirectedGraph.from_text("V1 -> V2 -> V3 -> V4; V1 <-> V3; V1 <-> V4")
    constraints = enumerate_tian_constraints(graph)
    [verma] = [c for c in constraints if c.stage == "district" and c.vertex == "V4"]
    assert verma.kernel_vertices == ("V4",)
    assert verma.invariant_in == ("V2",)
    assert set(verma.expression.free_variables) == {"V2", "V3", "V4"}

    scm = TinyADMG((0, 1, 2, 3), frozenset({(0, 1), (1, 2), (2, 3)}),
                   frozenset({(0, 2), (0, 3)}))
    nodes = ("V1", "V2", "V3", "V4")
    table = exact_binary_observational_distribution(scm, variant=0)
    assert sum((mass for _, mass in table), Fraction()) == 1
    for v3, v4 in product((0, 1), repeat=2):
        probabilities = [
            evaluate_probability_expression(
                verma.expression, table=table, node_labels=nodes,
                environment={"V2": v2, "V3": v3, "V4": v4},
            )
            for v2 in (0, 1)
        ]
        assert probabilities[0] == probabilities[1]


def test_order_validation_and_atomic_budget():
    chain = DAG.from_text("A -> B -> C")
    constraint, = enumerate_tian_constraints(chain)
    assert constraint.vertex == "C"
    assert constraint.stage == "observational"
    assert constraint.invariant_in == ("A",)
    assert enumerate_tian_constraints(chain, order=("A", "B", "C")) == (constraint,)
    with pytest.raises(IdentificationDomainError):
        enumerate_tian_constraints(chain, order=("B", "A", "C"))
    graph = AcyclicDirectedBidirectedGraph.from_text("V1 -> V2 -> V3 -> V4; V1 <-> V3; V1 <-> V4")
    with pytest.raises(TianConstraintBudgetExceeded):
        enumerate_tian_constraints(graph, max_states=1)


def test_small_admg_constraints_hold_in_independently_generated_exact_laws():
    nodes = ("A", "B", "C")
    pairs = tuple(combinations(range(3), 2))
    for edge_flags in product((0, 1), repeat=6):
        directed = frozenset(edge for edge, flag in zip(pairs, edge_flags[:3]) if flag)
        bidirected = frozenset(edge for edge, flag in zip(pairs, edge_flags[3:]) if flag)
        text = "; ".join(
            f"{nodes[a]} {mark} {nodes[b]}" for marks, mark in ((directed, "->"), (bidirected, "<->"))
            for a, b in sorted(marks)
        )
        graph = AcyclicDirectedBidirectedGraph.from_text("A; B; C" + ("; " + text if text else ""))
        constraints = enumerate_tian_constraints(graph)
        for variant in (0, 1):
            table = exact_binary_observational_distribution(
                TinyADMG((0, 1, 2), directed, bidirected), variant,
            )
            for constraint in constraints:
                grouped = {}
                fixed = tuple(v for v in nodes if v not in constraint.invariant_in)
                for bits in product((0, 1), repeat=3):
                    env = dict(zip(nodes, bits))
                    key = tuple(env[v] for v in fixed)
                    value = evaluate_probability_expression(
                        constraint.expression, table=table, node_labels=nodes, environment=env,
                    )
                    assert grouped.setdefault(key, value) == value
