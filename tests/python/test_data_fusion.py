from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import prod

import pytest

from causal_graph_algorithms.data_fusion import (
    DerivationStep,
    check_kernel_derivation,
    plan_ancestral_source_pruning,
)
from causal_graph_algorithms.directed_bidirected import (
    AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph,
)
from causal_graph_algorithms.errors import IdentificationDomainError
from causal_graph_algorithms.probability import Probability, ProbabilityExpression, Product, Ratio, Summation


def test_tabell_figure_2_a_does_not_discard_supplied_context() -> None:
    graph = DAG(DirectedBidirectedGraph(
        nodes=("X", "Y", "Z"), directed=(("X", "Y"), ("X", "Z"), ("Y", "Z")),
    ))
    inputs = (Probability("Z"), Probability(("X", "Y"), "Z"))
    plan = plan_ancestral_source_pruning(graph, Probability("Y", interventions="X"), inputs)
    assert plan.blocking_roles == ((1, "Z"),)
    assert plan.graph == graph
    assert plan.sources == inputs
    assert plan.source_formulas == inputs


def test_tabell_guards_strict_ancestry_and_constructs_marginals() -> None:
    graph = DAG(DirectedBidirectedGraph(
        nodes=("X", "Y", "Z"), directed=(("X", "Y"), ("Y", "Z")),
    ))
    experiment = Probability(("Y", "Z"), interventions="X")
    plan = plan_ancestral_source_pruning(
        graph, Probability("Y", interventions=("X", "Z")), (experiment, Probability("Z"))
    )
    assert not plan.blocking_roles
    assert plan.graph.topology.nodes == ("X", "Y")
    assert plan.query == Probability("Y", interventions="X")
    assert plan.sources == (Probability("Y", interventions="X"),)
    assert plan.source_formulas == (Summation("Z", experiment),)

    blocked = plan_ancestral_source_pruning(
        graph, Probability("Y", interventions="X"), (Probability("X", "Y"),)
    )
    assert blocked.blocking_roles == ((0, "Y"),)


def figure_8():
    graph = AcyclicDirectedBidirectedGraph(DirectedBidirectedGraph(
        nodes=("X", "Y", "Z", "S", "T"),
        directed=(("X", "Z"), ("Z", "Y"), ("X", "S"), ("T", "Z")),
        bidirected=(("X", "Y"),),
    ))
    inputs = (Probability(("X", "Y", "Z"), "S"), Probability(("Y", "Z"), "T", "X"))
    return graph, inputs


def test_do_search_figure_8_replays_exact_formula() -> None:
    graph, inputs = figure_8()
    result = check_kernel_derivation(graph, inputs, (
        DerivationStep("condition", 0, "X"),
        DerivationStep("marginalize", 2, "Y"),
        DerivationStep("drop_observations", 3, "S"),
        DerivationStep("observation_to_action", 4, "X"),
        DerivationStep("condition", 1, "Z"),
        DerivationStep("drop_observations", 6, "T"),
        DerivationStep("chain", 7, other=5),
        DerivationStep("marginalize", 8, "Z"),
    ))
    assert result.query == Probability("Y", interventions="X")
    assert result.required_parameters == ("S", "T")
    expected = Summation("Z", Product((
        Ratio(inputs[1], Summation("Y", inputs[1])),
        Summation("Y", Ratio(inputs[0], Summation(("Y", "Z"), inputs[0]))),
    )))
    assert result.formula == expected

    # Z has different laws in the two domains. The Y response given Z is shared.
    def evaluate(expr: ProbabilityExpression, values: dict[str, int]) -> Fraction:
        if isinstance(expr, Probability):
            y, z = values["Y"], values["Z"]
            response = Fraction(4 if y == z else 1, 5)
            if expr == inputs[0]:
                p_x = Fraction(1 if values["X"] else 3, 4)
                return p_x * Fraction(3 if z else 1, 4) * response
            assert expr == inputs[1]
            return Fraction(1 if z else 3, 4) * response
        if isinstance(expr, Ratio):
            return evaluate(expr.numerator, values) / evaluate(expr.denominator, values)
        if isinstance(expr, Product):
            return prod((evaluate(factor, values) for factor in expr.factors), start=Fraction(1))
        return sum((evaluate(expr.body, {**values, **dict(zip(expr.variables, assignment))})
                    for assignment in product((0, 1), repeat=len(expr.variables))), Fraction())

    assert evaluate(result.formula, {"X": 1, "Y": 1, "S": 1, "T": 1}) == Fraction(13, 20)


def test_do_search_rejects_failed_separation_and_bad_joint() -> None:
    graph, inputs = figure_8()
    with pytest.raises(IdentificationDomainError, match="separation"):
        check_kernel_derivation(graph, inputs, (DerivationStep("drop_observations", 1, "T"),))
    with pytest.raises(IdentificationDomainError, match="chain"):
        check_kernel_derivation(graph, inputs, (DerivationStep("chain", 1, other=0),))
    with pytest.raises(IdentificationDomainError, match="prior"):
        check_kernel_derivation(graph, inputs, (DerivationStep("condition", -1, "Z"),))
