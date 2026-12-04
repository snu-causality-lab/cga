import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from causal_graph_algorithms.counterfactual import CounterfactualDomainError
from causal_graph_algorithms.directed_bidirected import (
    AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph,
)
from causal_graph_algorithms.effect_on_treated import (
    IdentifiedEffectOnTreated, NonIdentifiedEffectOnTreated, identify_effect_on_treated,
)
from causal_graph_algorithms.path_specific_effect import (
    IdentifiedPathSpecificEffect, NonIdentifiedPathSpecificEffect, identify_path_specific_effect,
)
from tests.python.counterfactual_oracles import binary_noise, formula_value, response
from tests.python.test_recanting_district import _longitudinal_graph


def _ett_graph(figure):
    path = Path(__file__).parents[1] / "fixtures" / "papers" / "shpitser_pearl_2009_ett.json"
    specification = json.loads(path.read_text(encoding="utf-8"))["cases"][figure]
    return AcyclicDirectedBidirectedGraph(DirectedBidirectedGraph(
        nodes=specification["nodes"], directed=specification["directed"],
        bidirected=specification["bidirected"],
    ))


def _binary_spaces(graph):
    return {vertex: ("0", "1") for vertex in graph.topology.nodes}


def _ett_oracle(model, *, intervention="0", observed="1", outcome="1"):
    selected = tuple((noise, mass) for noise, mass in model[2]
                     if response("X", {}, model, noise) == observed)
    return (sum(mass for noise, mass in selected
                if response("Y", {"X": intervention}, model, noise) == outcome)
            / sum(mass for _, mass in selected))


def _xor(*bits):
    return str(sum(int(bit) for bit in bits) % 2)


def test_ett_figure_1_frontdoor_formula_exact():
    graph = _ett_graph("Figure 1(a)")
    result = identify_effect_on_treated(
        graph, treatment="X", intervention_value="0", observed_value="1",
        outcomes={"Y": "1"}, state_spaces=_binary_spaces(graph),
    )
    assert isinstance(result, IdentifiedEffectOnTreated)
    assert result.route == "district"
    assert not result.formula.free_indices
    model = (
        ("X", "Z", "Y"),
        {"X": lambda row, noise: _xor(noise[0], noise[1]),
         "Z": lambda row, noise: _xor(row["X"], noise[2]),
         "Y": lambda row, noise: _xor(row["Z"], noise[0], noise[3])},
        binary_noise(tuple(map(Fraction, ("1/4", "1/3", "1/5", "1/8")))),
    )
    assert formula_value(result.formula, model, experiment_interventions=[()]) == _ett_oracle(model)


def test_ett_figure_3_graph_obstruction_and_binary_reduction():
    graph = _ett_graph("Figure 3(a)")
    settings = dict(treatment="X", intervention_value="0", observed_value="1", outcomes={"Y": "1"})
    alphabets = _binary_spaces(graph)
    negative = identify_effect_on_treated(graph, **settings,
                                           state_spaces=alphabets | {"X": ("0", "1", "2")})
    assert isinstance(negative, NonIdentifiedEffectOnTreated)
    assert negative.witness.bidirected_path == ("X", "S", "Y")
    result = identify_effect_on_treated(graph, **settings, state_spaces=alphabets)
    assert isinstance(result, IdentifiedEffectOnTreated)
    assert result.route == "binary_treatment"
    model = (
        ("S", "Z", "X", "Y"),
        {"S": lambda row, noise: _xor(noise[0], noise[1], noise[2]),
         "Z": lambda row, noise: _xor(row["S"], noise[3]),
         "X": lambda row, noise: _xor(row["Z"], noise[0], noise[4]),
         "Y": lambda row, noise: _xor(row["X"], noise[1], noise[5])},
        binary_noise(tuple(map(Fraction, ("1/4", "1/3", "1/5", "1/8", "1/7", "1/9")))),
    )
    assert formula_value(result.formula, model, experiment_interventions=[()]) == _ett_oracle(model)


def test_ett_consistency_and_nondescendant_reductions():
    graph = AcyclicDirectedBidirectedGraph.from_text("X -> Y; X <-> Y; X <-> Z")
    for outcomes, value, route in (({"Y": "1"}, "1", "consistency"),
                                    ({"Z": "1"}, "0", "no_ancestral_treatment")):
        result = identify_effect_on_treated(
            graph, treatment="X", intervention_value=value, observed_value="1",
            outcomes=outcomes, state_spaces=_binary_spaces(graph),
        )
        assert isinstance(result, IdentifiedEffectOnTreated)
        assert result.route == route
        assert result.formula.kernel.conditioned_on == ("X",)


_LONGITUDINAL_SELECTED = (("A0", "M1", "Y"), ("A0", "M1", "M2", "Y"), ("A1", "M2", "Y"))


def test_path_specific_paper_figure_4_and_both_figure_5_failures():
    query = dict(active={"A0": "1", "A1": "1"}, baseline={"A0": "0", "A1": "0"},
                 outcomes={"Y": "1"}, selected_paths=_LONGITUDINAL_SELECTED)
    positive_graph = _longitudinal_graph()
    result = identify_path_specific_effect(positive_graph, **query, state_spaces=_binary_spaces(positive_graph))
    assert isinstance(result, IdentifiedPathSpecificEffect)
    assert not result.formula.free_indices
    for graph, expected in ((_longitudinal_graph(extra_bidirected=(("L2", "M2"),)), "A1"),
                             (_longitudinal_graph(extra_directed=(("M1", "L2"),)), "A0")):
        result = identify_path_specific_effect(graph, **query, state_spaces=_binary_spaces(graph))
        assert isinstance(result, NonIdentifiedPathSpecificEffect)
        assert result.reason == "recanting_district"
        assert result.witness.treatment == expected


def test_path_specific_longitudinal_formula_matches_joint_structural_response():
    graph = _longitudinal_graph()
    query = dict(active={"A0": "1", "A1": "1"}, baseline={"A0": "0", "A1": "0"},
                 outcomes={"Y": "1"}, selected_paths=_LONGITUDINAL_SELECTED)
    result = identify_path_specific_effect(graph, **query, state_spaces=_binary_spaces(graph))
    assert isinstance(result, IdentifiedPathSpecificEffect)
    nodes = ("A0", "L1", "M1", "A1", "L2", "M2", "Y")
    noises = binary_noise(tuple(map(Fraction, ("1/4", "1/3", "1/5", "1/6", "1/7", "1/8", "1/9", "1/10"))))
    equations = {
        "A0": lambda row, n: str(n[1]),
        "L1": lambda row, n: _xor(row["A0"], n[0], n[2]),
        "M1": lambda row, n: _xor(row["A0"], row["L1"], n[3]),
        "A1": lambda row, n: _xor(row["M1"], n[4]),
        "L2": lambda row, n: _xor(row["L1"], row["A1"], n[0], n[5]),
        "M2": lambda row, n: _xor(row["M1"], row["A1"], row["L2"], n[6]),
        "Y": lambda row, n: _xor(row["A0"], row["L1"], row["M1"], row["A1"],
                                 row["L2"], row["M2"], n[0], n[7]),
    }
    model = (nodes, equations, noises)

    # Evaluate the treatment at each outgoing edge of this published example.
    def target(n):
        l1 = _xor(0, n[0], n[2])
        m1 = _xor(1, l1, n[3])
        l2 = _xor(l1, 0, n[0], n[5])
        m2 = _xor(m1, 1, l2, n[6])
        return _xor(0, l1, m1, 0, l2, m2, n[0], n[7])

    observed_rows = tuple((tuple(response(v, {}, model, n) for v in nodes), p) for n, p in noises)
    observed_model = (nodes, {v: (lambda _, row, i=i: row[i]) for i, v in enumerate(nodes)}, observed_rows)
    expected = sum(p for n, p in noises if target(n) == "1")
    assert formula_value(result.formula, observed_model, experiment_interventions=[()]) == expected


def test_path_specific_mediation_against_shared_noise_and_joint_outcome():
    graph = DAG.from_text("A -> M -> Y; A -> Y")
    model = (
        ("A", "M", "Y"),
        {"A": lambda row, noise: str(noise[0]),
         "M": lambda row, noise: _xor(row["A"], noise[1]),
         "Y": lambda row, noise: _xor(row["A"], row["M"], noise[2])},
        binary_noise(tuple(map(Fraction, ("1/4", "1/3", "1/5")))),
    )
    for y, m in product(("0", "1"), repeat=2):
        result = identify_path_specific_effect(
            graph, active={"A": "1"}, baseline={"A": "0"},
            outcomes={"Y": y, "M": m}, selected_paths=(("A", "M"), ("A", "M", "Y")),
            state_spaces=_binary_spaces(graph),
        )
        assert isinstance(result, IdentifiedPathSpecificEffect)
        assert not result.formula.free_indices
        exact = sum(mass for noise, mass in model[2]
                    if response("M", {"A": "1"}, model, noise) == m
                    and response("Y", {"A": "0", "M": m}, model, noise) == y)
        assert formula_value(result.formula, model, experiment_interventions=[()]) == exact


def test_path_specific_distinguishes_total_effect_hedge_from_recanting():
    graph = AcyclicDirectedBidirectedGraph.from_text("A -> Y; A <-> Y")
    result = identify_path_specific_effect(
        graph, active={"A": "1"}, baseline={"A": "0"}, outcomes={"Y": "1"},
        selected_paths=[("A", "Y")], state_spaces=_binary_spaces(graph),
    )
    assert isinstance(result, NonIdentifiedPathSpecificEffect)
    assert result.reason == "total_effect_nonidentified"
    assert result.witness.outcomes == ("Y",)


def test_path_specific_rejects_malformed_query_and_handles_equal_settings():
    graph = DAG.from_text("A -> M -> Y; M -> L -> Y")
    query = dict(active={"A": "0"}, baseline={"A": "0"}, outcomes={"Y": "1"},
                 state_spaces=_binary_spaces(graph))
    assert isinstance(identify_path_specific_effect(
        graph, selected_paths=[("A", "M", "Y")], **query,
    ), IdentifiedPathSpecificEffect)
    with pytest.raises(CounterfactualDomainError):
        identify_path_specific_effect(graph, selected_paths=[("A", "Y")], **query)
    with pytest.raises(CounterfactualDomainError):
        identify_effect_on_treated(graph, treatment="A", intervention_value="2", observed_value="0",
                                   outcomes={"Y": "1"}, state_spaces=_binary_spaces(graph))
