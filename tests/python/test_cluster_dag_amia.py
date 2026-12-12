from fractions import Fraction
from itertools import product

import pytest

from causal_graph_algorithms.adjustment import adjustment_set_is_valid
from causal_graph_algorithms.cluster_dag import ClusterDAG, ClusterPartition, identify_cluster_causal_effect
from causal_graph_algorithms.identification import IdentifiedEffect, NonIdentifiedEffect

from tests.python.id_oracles import evaluate_probability_expression


_UPSTREAM = ("INT", "VTUB", "KINK", "VLNG", "SHUNT", "VALV", "ARTCO2", "TPR")
_MEDIATORS = ("SAO2", "CCHL", "HR", "CO")
_DIRECTED = (("Z", "PVS"), ("Z", "M"), ("Z", "BP"), ("PVS", "M"), ("M", "BP"))
_CONFOUNDING = (("Z", "PVS"), ("Z", "BP"))


def _published_figure_two(panel: str) -> ClusterDAG:
    # Anand–Hripcsak (AMIA 2024), Figure 2 and its descriptions.
    if panel in ("a", "b"):
        partition = ClusterPartition({"Z": _UPSTREAM, "PVS": "PVS", "M": _MEDIATORS, "BP": "BP"})
        return ClusterDAG.from_edges(partition, directed=_DIRECTED, bidirected=() if panel == "a" else _CONFOUNDING)
    if panel == "c":
        measured = tuple(v for v in _UPSTREAM if v not in ("TPR", "SHUNT"))
        partition = ClusterPartition({"Z": measured, "PVS": "PVS", "BP": "BP"})
        return ClusterDAG.from_edges(
            partition, directed=(("Z", "PVS"), ("Z", "BP"), ("PVS", "BP")), bidirected=_CONFOUNDING,
        )
    assert panel == "d"
    partition = ClusterPartition({
        "INT": "INT", "Z1": ("VTUB", "KINK", "VLNG"), "Z2": ("ARTCO2", "VALV"), "PVS": "PVS", "BP": "BP",
    })
    return ClusterDAG.from_edges(
        partition,
        directed=(("INT", "Z1"), ("INT", "Z2"), ("INT", "BP"), ("Z1", "Z2"), ("Z1", "PVS"),
                  ("Z2", "PVS"), ("Z2", "BP"), ("PVS", "BP")),
        bidirected=(("Z2", "PVS"), ("INT", "BP")),
    )


def _binary_mass(value: int, numerator: int, denominator: int) -> Fraction:
    return Fraction(numerator if value else denominator - numerator, denominator)


def _synthetic_alarm_like_scm(confounded: bool, treatment: int | None = None):
    """Exact synthetic law on two joint values per cluster, ordered Z, PVS, M, BP."""
    table = []
    for z, x, m, y in product(range(2), repeat=4):
        if treatment is not None and x != treatment:
            continue
        probability = Fraction()
        for u, v in product(range(2), repeat=2):
            z_numerator = 1 + u + 2 * v if confounded else 2
            x_numerator = 1 + 2 * z + (u if confounded else 0)
            y_numerator = 1 + m + 2 * z + (v if confounded else 0)
            mass = Fraction(1, 4) * _binary_mass(z, z_numerator, 5)
            if treatment is None:
                mass *= _binary_mass(x, x_numerator, 5)
            probability += mass * _binary_mass(m, 1 + 2 * x + z, 5) * _binary_mass(y, y_numerator, 6)
        table.append(((z, x, m, y), probability))
    return tuple(table)


@pytest.mark.parametrize("panel", ("a", "b"))
def test_amia_adjustment_and_conditional_front_door_identify(panel: str) -> None:
    graph = _published_figure_two(panel)
    result = identify_cluster_causal_effect(graph, interventions="PVS", outcomes="BP")
    assert isinstance(result, IdentifiedEffect)
    assert adjustment_set_is_valid(
        graph.graph, interventions="PVS", outcomes="BP", adjustment="Z",
    ) == (panel == "a")

    table = _synthetic_alarm_like_scm(confounded=panel == "b")
    values = []
    for treatment in (0, 1):
        expected = sum(
            mass for (_, _, _, y), mass in _synthetic_alarm_like_scm(panel == "b", treatment) if y == 1
        )
        values.append(evaluate_probability_expression(
            result.formula, table=table, node_labels=graph.topology.nodes,
            environment={"PVS": treatment, "BP": 1},
        ))
        assert values[-1] == expected
    assert values[0] != values[1]


def test_amia_unobserved_mediators_and_refined_confounder_clusters() -> None:
    for panel, expected in (("c", NonIdentifiedEffect), ("d", IdentifiedEffect)):
        graph = _published_figure_two(panel)
        assert isinstance(identify_cluster_causal_effect(graph, interventions="PVS", outcomes="BP"), expected)

    refined = _published_figure_two("d")
    assert adjustment_set_is_valid(refined.graph, interventions="PVS", outcomes="BP", adjustment=("Z2", "INT"))
    assert not adjustment_set_is_valid(refined.graph, interventions="PVS", outcomes="BP", adjustment="Z2")
