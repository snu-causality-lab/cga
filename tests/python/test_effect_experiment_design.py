from fractions import Fraction
from itertools import combinations, product

import pytest

from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, DirectedBidirectedGraph
from causal_graph_algorithms.effect_experiment_design import find_minimum_cost_effect_design
from causal_graph_algorithms.generalized_identification import (
    IdentifiedGeneralizedEffect,
    identify_generalized_causal_effect,
)
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def test_akbari_2025_figure_8_requires_two_cheap_regimes():
    target = ("s1", "s2", "s3")
    outside = ("v1", "v2", "v3", "v4")
    graph = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=target + outside,
        directed=(("v1", "v2"), ("v2", "s1"), ("s1", "s2"), ("s2", "s3"),
                  ("v4", "v3"), ("v3", "s2")),
        bidirected=(("s1", "v1"), ("v1", "s2"), ("v2", "s2"), ("s1", "s3"),
                    ("s3", "v3"), ("s3", "v4"), ("v4", "s2")),
    ))
    costs = dict.fromkeys(outside, 5)
    design = find_minimum_cost_effect_design(graph, target, costs=costs)
    assert design is not None
    assert design.targets == (("s1",), ("s2",))
    assert design.total_cost == 2
    assert isinstance(design.identification, IdentifiedGeneralizedEffect)
    assert not isinstance(identify_generalized_causal_effect(
        graph, outcomes=target, interventions=outside, experiment_interventions=((), ("s1", "s2")),
    ), IdentifiedGeneralizedEffect)
    no_targets = find_minimum_cost_effect_design(graph, target, costs=costs, allowed=outside)
    assert no_targets is not None
    assert len(no_targets.targets) == 1 and no_targets.total_cost == 10


def test_effect_design_agrees_with_direct_g_id_over_small_regime_menus():
    nodes = ("A", "B", "C")
    menus = (
        tuple(combinations(("A",), 1)),
        (("A",), ("B",)),
        (("B",), ("C",)),
    )
    costs = {"A": Fraction(1, 2), "B": 2, "C": 3}
    arrows = tuple(combinations(nodes, 2))
    for directed, bidirected in (
        (arrows[:2], arrows[:2]), (arrows[:1], arrows[1:]), (arrows[1:], arrows[1:]),
    ):
        graph = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
            nodes=nodes, directed=directed, bidirected=bidirected,
        ))
        for target, menu in product((("B", "C"), ("C",)), menus):
            allowed = tuple(regime[0] for regime in menu)
            regimes = tuple(regime for size in range(1, len(allowed) + 1)
                            for regime in combinations(allowed, size))
            outside = tuple(node for node in nodes if node not in target)
            minima = []
            for size in range(len(regimes) + 1):
                for experiments in combinations(regimes, size):
                    formula = identify_generalized_causal_effect(
                        graph, outcomes=target, interventions=outside,
                        experiment_interventions=((), *experiments),
                    )
                    if isinstance(formula, IdentifiedGeneralizedEffect):
                        minima.append(sum((costs[v] for row in experiments for v in row), Fraction()))
            actual = find_minimum_cost_effect_design(graph, target, allowed=allowed, costs=costs)
            assert (None if actual is None else actual.total_cost) == min(minima, default=None)
    with pytest.raises(SearchBudgetExceeded):
        find_minimum_cost_effect_design(graph, ("B", "C"), max_states=0)
