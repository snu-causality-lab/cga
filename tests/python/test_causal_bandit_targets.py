from itertools import combinations

import pytest

from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph, GraphValidationError
from causal_graph_algorithms.causal_bandit_targets import interventional_border, possibly_optimal_intervention_sets
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def _definition_border(graph, reward, intervened):
    raw = graph.topology
    directed = {(a, b) for a, b in raw.directed if b not in intervened}
    ancestors = {reward}
    while True:
        previous = len(ancestors)
        ancestors.update(a for a, b in directed if b in ancestors)
        if len(ancestors) == previous:
            break
    candidates = tuple(v for v in raw.nodes if v in ancestors - {reward})
    directed = {(a, b) for a, b in directed if {a, b} <= ancestors}
    bidirected = {
        (a, b) for a, b in raw.bidirected if {a, b} <= ancestors and not {a, b} & set(intervened)
    }
    for size in range(len(candidates) + 1):
        for subset in combinations(candidates, size):
            territory = {reward, *subset}
            if any(a in territory and b not in territory for a, b in directed):
                continue
            if any((a in territory) != (b in territory) for a, b in bidirected):
                continue
            parents = {a for a, b in directed if b in territory and a not in territory}
            return tuple(vertex for vertex in raw.nodes if vertex in parents)
    raise AssertionError("the ancestral set is a territory")


def test_lee_bareinboim_2018_figure_four():
    graph = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes="STWXYZ",
        directed=(("S", "W"), ("W", "Y"), ("T", "X"), ("T", "Y"), ("Z", "X"), ("X", "Y")),
        bidirected=(("W", "X"), ("Z", "Y")),
    ))
    result = interventional_border(graph, "Y")
    assert result.territory == ("W", "X", "Y", "Z")
    assert result.border == ("S", "T")
    assert possibly_optimal_intervention_sets(graph, "Y") == (
        ("S", "T"), ("T", "W"), ("T", "W", "X"),
    )
    vertices = "STWXZ"
    fixed_points = tuple(
        chosen for size in range(len(vertices) + 1) for chosen in combinations(vertices, size)
        if _definition_border(graph, "Y", chosen) == chosen
    )
    assert fixed_points == possibly_optimal_intervention_sets(graph, "Y")


def test_nonmanipulable_intermediate_creates_a_new_candidate():
    graph = DAG.from_text("A -> B; B -> Y")
    assert possibly_optimal_intervention_sets(graph, "Y") == (("B",),)
    assert possibly_optimal_intervention_sets(graph, "Y", nonmanipulable=("B",)) == (("A",),)
    assert possibly_optimal_intervention_sets(graph, "Y", nonmanipulable=("A", "B")) == ((),)
    with pytest.raises(GraphValidationError):
        possibly_optimal_intervention_sets(graph, "Y", nonmanipulable=("Y",))
    with pytest.raises(SearchBudgetExceeded):
        possibly_optimal_intervention_sets(graph, "Y", max_states=0)


def test_lee_bareinboim_2019_figure_one_includes_the_unmanipulated_regime():
    graph = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes="XZY", directed=(("X", "Z"), ("Z", "Y")), bidirected=(("X", "Y"),),
    ))
    assert possibly_optimal_intervention_sets(graph, "Y") == ((), ("Z",))
    assert possibly_optimal_intervention_sets(graph, "Y", nonmanipulable="Z") == ((), ("X",))
