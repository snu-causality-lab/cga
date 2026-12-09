from fractions import Fraction
from itertools import permutations, product

import pytest

from causal_graph_algorithms import (
    DAG,
    DirectedBidirectedGraph,
    RecoveryDomainError,
    recover_selection_odds_ratio,
)

from .counterfactual_oracles import formula_value


def _graph(edges):
    return DAG.from_graph(DirectedBidirectedGraph(nodes=("X", "Y", "W", "S"), directed=edges))


def _odds_ratio(graph, *, stratum=()):
    return recover_selection_odds_ratio(
        graph, exposure="X", outcome="Y", selection="S", stratum=stratum,
    )


def test_chen_pearl_figure_2_recovers_the_population_odds_ratio():
    graph = _graph((("X", "Y"), ("X", "S"), ("Y", "W"), ("W", "S")))
    assert _odds_ratio(graph) is None

    def cell(value, probability):
        return probability if value else 1 - probability

    mass = {
        (x, y, w, s): (
            cell(x, Fraction(2, 5))
            * cell(y, (Fraction(1, 5), Fraction(3, 4))[x])
            * cell(w, (Fraction(1, 4), Fraction(2, 3))[y])
            * cell(s, Fraction(1 + x + 2 * w, 6))
        )
        for x, y, w, s in product((0, 1), repeat=4)
    }
    nodes = graph.topology.nodes
    equations = {node: lambda _, row, i=i: str(row[i]) for i, node in enumerate(nodes)}
    population = (nodes, equations, tuple(mass.items()))
    selected = (nodes, equations, tuple((row, p) for row, p in mass.items() if row[3] == 1))

    def marginal_odds(model):
        cells = {
            (x, y): sum(p for row, p in model[2] if row[:2] == (x, y))
            for x, y in product((0, 1), repeat=2)
        }
        return cells[0, 0] * cells[1, 1] / (cells[0, 1] * cells[1, 0])

    assert marginal_odds(population) == 12
    assert marginal_odds(selected) == Fraction(72, 7)
    for w in ("0", "1"):
        formula = _odds_ratio(graph, stratum=(("W", w),))
        assert formula is not None
        assert formula_value(formula, selected, experiment_interventions=((),)) == 12


def test_chen_pearl_figure_4_fails_both_eligible_orders():
    graph = _graph((("X", "Y"), ("W", "Y"), ("X", "S"), ("W", "S")))
    assert _odds_ratio(graph) is None
    assert _odds_ratio(graph, stratum=(("W", "0"),)) is None


@pytest.mark.parametrize("arcs", [(), (("W1", "Y"), ("W3", "X"))])
def test_chen_pearl_figure_9c_fails_every_order_with_or_without_curved_arrows(arcs):
    covariates = ("W1", "W2", "W3")
    graph = DAG.from_graph(DirectedBidirectedGraph(
        nodes=(*covariates, "X", "Y", "S"),
        directed=(("W1", "X"), ("W1", "W2"), ("W3", "W2"), ("W3", "Y"),
                  ("X", "Y"), ("W2", "S"), *arcs),
    ))
    for size in range(len(covariates) + 1):
        for order in permutations(covariates, size):
            assert _odds_ratio(graph, stratum=tuple((v, "0") for v in order)) is None


def test_chen_pearl_rejects_a_nonsink_and_overlapping_roles():
    with pytest.raises(RecoveryDomainError, match="sink"):
        _odds_ratio(_graph((("X", "Y"), ("S", "W"))))
    graph = _graph((("X", "Y"), ("Y", "S")))
    with pytest.raises(RecoveryDomainError, match="distinct"):
        _odds_ratio(graph, stratum=(("S", "1"),))
    with pytest.raises(RecoveryDomainError, match="distinct"):
        _odds_ratio(graph, stratum=(("W", "0"), ("W", "1")))
    with pytest.raises(RecoveryDomainError, match="X.*Y"):
        _odds_ratio(_graph((("X", "S"), ("Y", "S"))))


@pytest.mark.parametrize("stratum", [("W0",), (("W",),)])
def test_odds_ratio_rejects_strata_without_vertex_state_pairs(stratum):
    graph = _graph((("X", "Y"), ("X", "S"), ("Y", "W"), ("W", "S")))
    with pytest.raises(RecoveryDomainError, match="vertex/state pairs"):
        _odds_ratio(graph, stratum=stratum)


def test_odds_ratio_uses_supplied_order_and_state_labels():
    graph = DAG.from_graph(DirectedBidirectedGraph(
        nodes=("X", "Y", "W1", "W2", "S"),
        directed=(("X", "Y"), ("X", "W1"), ("W1", "W2"),
                  ("Y", "W2"), ("W2", "S"), ("X", "S")),
    ))
    stratum = (("W1", "low"), ("W2", "high"))
    assert _odds_ratio(graph, stratum=stratum[::-1]) is None
    formula = recover_selection_odds_ratio(
        graph, exposure="X", outcome="Y", selection="S", selection_value="sampled",
        exposure_values=("untreated", "treated"), outcome_values=("well", "ill"),
        stratum=stratum,
    )
    assert formula is not None
    first_cell = formula.numerator.factors[0]
    assert first_cell.kernel.conditioned_on == ("W1", "W2", "S")
    assert tuple((node, value.state) for node, value in first_cell.bindings) == (
        ("X", "untreated"), ("Y", "well"), *stratum, ("S", "sampled"),
    )
