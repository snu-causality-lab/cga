from fractions import Fraction
from itertools import combinations, product

import pytest

from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, DAG, IdentificationDomainError
from causal_graph_algorithms.tian_constraints import (
    TianConstraintBudgetExceeded,
    enumerate_tian_constraints,
)

from .id_oracles import TinyADMG, evaluate_probability_expression, exact_binary_observational_distribution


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
