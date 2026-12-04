from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import pytest

from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph, MissingnessGraph
from causal_graph_algorithms.missing_data_full_law import (
    NabiFullLawFormula,
    NabiFullLawObstruction,
    MissingDataBudgetExceeded,
    MissingDataSupportError,
    nabi_full_law,
)

from .id_oracles import TinyADMG, exact_binary_observational_distribution


def _source():
    path = Path(__file__).parents[1] / "fixtures" / "papers" / "nabi_2020_missing_data_full_law.json"
    return json.loads(path.read_text())


def _graph(case, *, add_colluding_edge=False):
    arcs = case["bidirected"] + ([case["scenario_4_additional_edge"]] if add_colluding_edge else [])
    graph = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=case["nodes"], directed=case["directed"], bidirected=arcs,
    ))
    return MissingnessGraph(graph, case["responses"])


def test_nabi_figure_2b_reports_colluding_paths_with_added_latent_confounding():
    graph = _graph(_source(), add_colluding_edge=True)
    result = nabi_full_law(
        graph, state_spaces={x: ("0", "1") for x, _ in graph.response_pairs},
        responses={"R1": 1, "R2": 0, "R3": 0},
    )
    assert isinstance(result, NabiFullLawObstruction)
    assert dict(result.paths)["X1"] == ("X1", "R3", "R1")
    assert set(dict(result.paths)) == {"X1", "X2", "X3"}


def test_nabi_figure_2b_recovers_every_cell_of_an_independent_binary_scm():
    case = _source()
    graph = _graph(case)
    pos = {node: i for i, node in enumerate(case["nodes"])}
    oracle = TinyADMG(
        tuple(pos.values()),
        frozenset((pos[x], pos[y]) for x, y in case["directed"]),
        frozenset(tuple(sorted((pos[x], pos[y]))) for x, y in case["bidirected"]),
    )
    observed = defaultdict(Fraction)
    truth = exact_binary_observational_distribution(oracle, variant=1)
    for bits, mass in truth:
        observed[tuple(str(bit) if r else None for bit, r in zip(bits[:3], bits[3:], strict=True))] += mass
    for flags in product((0, 1), repeat=3):
        result = nabi_full_law(
            graph, state_spaces={f"X{i}": ("0", "1") for i in (1, 2, 3)},
            responses=dict(zip(("R1", "R2", "R3"), flags, strict=True)),
        )
        assert isinstance(result, NabiFullLawFormula)
        for bits, mass in truth:
            if bits[3:] == flags:
                assert result.evaluate(observed, tuple(map(str, bits[:3]))) == mass


def test_missingness_support_is_checked_without_requiring_full_cartesian_support():
    graph = MissingnessGraph(DAG.from_text("X; RX"), {"X": "RX"})
    result = nabi_full_law(graph, state_spaces={"X": ("a", "b")}, responses={"RX": 0})
    assert isinstance(result, NabiFullLawFormula)
    observables = {("a",): Fraction(2, 3), (None,): Fraction(1, 3)}
    assert result.evaluate(observables, ("a",)) == Fraction(1, 3)
    assert result.evaluate(observables, ("b",)) == 0
    with pytest.raises(MissingDataSupportError, match="positiv"):
        result.evaluate({("a",): Fraction(1)}, ("a",))
    with pytest.raises(MissingDataSupportError, match="positiv"):
        result.evaluate({(None,): Fraction(1)}, ("a",))


def test_rejects_disconnected_complete_case_support_in_a_fully_observed_stratum():
    graph = MissingnessGraph(DAG.from_text("X -> Y; RX; RY"), {"X": "RX", "Y": "RY"})
    result = nabi_full_law(
        graph, state_spaces={"X": ("0", "1"), "Y": ("0", "1")}, responses={"RX": 0, "RY": 0},
    )
    assert isinstance(result, NabiFullLawFormula)
    diagonal = {
        ("0", "0"): Fraction(1, 7), ("1", "1"): Fraction(1, 7),
        ("0", None): Fraction(1, 7), ("1", None): Fraction(1, 7),
        (None, "0"): Fraction(1, 7), (None, "1"): Fraction(1, 7),
        (None, None): Fraction(1, 7),
    }
    with pytest.raises(MissingDataSupportError, match="Cartesian"):
        result.evaluate(diagonal, ("0", "0"))


def test_distinguishes_exhausted_budget_from_an_obstruction():
    model = MissingnessGraph(DAG.from_text("X; RX"), {"X": "RX"})
    with pytest.raises(MissingDataBudgetExceeded):
        nabi_full_law(model, state_spaces={"X": ("0", "1")}, responses={"RX": 1}, max_patterns=1)
