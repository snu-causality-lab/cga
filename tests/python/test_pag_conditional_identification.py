from fractions import Fraction

import pytest

from causal_graph_algorithms import (
    CausalPAG,
    EndpointMarkedGraph,
    IdentificationDomainError,
    Mark,
    MaximalAncestralGraph,
    Probability,
    SearchBudgetExceeded,
)
from causal_graph_algorithms.pag_conditional_identification import (
    IdentifiedConditionalPAGEffect,
    UnresolvedConditionalPAGEffect,
    identify_pag_conditional_effect,
)

from .id_oracles import (
    TinyADMG,
    evaluate_probability_expression,
    exact_binary_conditional_interventional_probability,
    exact_binary_observational_distribution,
)


def _from_directed_seed(nodes: str, arrows: str) -> CausalPAG:
    seed = EndpointMarkedGraph(
        nodes=tuple(nodes),
        edges=((source, Mark.TAIL, target, Mark.ARROW) for source, target in arrows.split()),
    )
    return CausalPAG.from_mag(MaximalAncestralGraph.from_graph(seed))


def test_r86_figure_five_exchanges_both_ways_and_evaluates_the_conditional() -> None:
    nodes = tuple("ABCEFGY")
    arrows = "AB BE BF CE FE GE GF BY EY FY"
    pag = _from_directed_seed("".join(nodes), arrows)
    assert pag.topology.edge("A", "B") == (Mark.CIRCLE, Mark.CIRCLE)
    assert pag.topology.edge("B", "E") == (Mark.CIRCLE, Mark.ARROW)

    result = identify_pag_conditional_effect(pag, outcomes="Y", interventions=("A", "F"), conditioned_on=("B", "E"))
    assert isinstance(result, IdentifiedConditionalPAGEffect)
    assert [(move.variables, move.direction) for move in result.exchanges] == [
        (("A",), "action_to_observation"),
        (("E",), "observation_to_action"),
    ]
    assert result.formula.free_variables <= {"A", "B", "E", "F", "Y"}

    scm = TinyADMG(
        tuple(range(len(nodes))),
        frozenset((nodes.index(a), nodes.index(b)) for a, b in arrows.split()),
        frozenset(),
    )
    environment = {"A": 1, "B": 0, "E": 1, "F": 1, "Y": 1}
    table = exact_binary_observational_distribution(scm, 0)
    expected = exact_binary_conditional_interventional_probability(
        scm,
        outcomes=(nodes.index("Y"),),
        conditioned_on=(nodes.index("B"), nodes.index("E")),
        interventions=(nodes.index("A"), nodes.index("F")),
        values={nodes.index(label): value for label, value in environment.items()},
        variant=0,
    )
    paper_formula = Probability("Y", conditioned_on=("B", "E", "F"))
    for formula in (paper_formula, result.formula):
        assert evaluate_probability_expression(formula, table=table, node_labels=nodes, environment=environment) == expected
    assert Fraction(0) < expected < Fraction(1)


def test_r86_figure_four_b_returns_line_seven_path_and_unresolved_status() -> None:
    pag = _from_directed_seed("WTXZY", "WX WZ TX TZ XZ WY ZY")
    assert pag.topology.edge("X", "Z") == (Mark.CIRCLE, Mark.CIRCLE)

    result = identify_pag_conditional_effect(pag, outcomes="Y", interventions="X", conditioned_on="Z")

    assert isinstance(result, UnresolvedConditionalPAGEffect)
    assert result.stage == "action_exchange"
    assert result.blocked_exchange == ("X",)
    assert result.definite_connecting_path == ("X", "W", "Y")
    assert result.marginal_failure is None


def test_marginal_idp_failure_is_reported_as_unresolved_conditional_result() -> None:
    pag = _from_directed_seed("ABCEFGY", "AB BE BF CE FE GE GF BY EY FY")
    result = identify_pag_conditional_effect(pag, outcomes="Y", interventions="B", conditioned_on="C")
    assert isinstance(result, UnresolvedConditionalPAGEffect)
    assert result.stage == "marginal_idp"
    assert result.marginal_failure is not None
    assert set(result.marginal_failure.outcomes) == {"C", "Y"}


def test_observational_shortcut_and_validation() -> None:
    pag = _from_directed_seed("AB", "AB")
    result = identify_pag_conditional_effect(pag, outcomes="B", conditioned_on="A", max_path_extensions=0)
    assert isinstance(result, IdentifiedConditionalPAGEffect)
    assert result.formula == Probability("B", conditioned_on="A")
    with pytest.raises(IdentificationDomainError, match="disjoint"):
        identify_pag_conditional_effect(pag, outcomes="B", interventions="A", conditioned_on="A")
    with pytest.raises(IdentificationDomainError, match="nonnegative integer"):
        identify_pag_conditional_effect(pag, outcomes="B", max_path_extensions=True)


def test_path_budget_can_expire_without_an_identification_verdict() -> None:
    pag = _from_directed_seed("WTXZY", "WX WZ TX TZ XZ WY ZY")
    with pytest.raises(SearchBudgetExceeded, match="max_path_extensions=0"):
        identify_pag_conditional_effect(pag, outcomes="Y", interventions="X", conditioned_on="Z", max_path_extensions=0)
