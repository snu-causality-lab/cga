import pytest

from causal_graph_algorithms.directed_bidirected import DAG, DirectedBidirectedGraph
from causal_graph_algorithms.errors import IdentificationDomainError
from causal_graph_algorithms.functional_dependencies import (
    functional_conditioning_closure,
    functional_latent_projection,
    identify_effect_with_hidden_functional_variables,
)
from causal_graph_algorithms.identification import IdentifiedEffect, NonIdentifiedEffect, identify_causal_effect
from causal_graph_algorithms.projection import latent_projection
from causal_graph_algorithms.separation import d_separated


def _dag(nodes, directed):
    return DAG.from_graph(DirectedBidirectedGraph(nodes=nodes, directed=directed))


def test_chen_darwiche_figure_2_functional_conditioning():
    graph = _dag("ABCDEFGHI", [
        ("A", "C"), ("C", "D"), ("B", "E"), ("D", "E"), ("D", "F"),
        ("E", "G"), ("E", "H"), ("F", "I"),
    ])
    assert not d_separated(graph, "G", "I", "A")
    closure = functional_conditioning_closure(graph, ("D", "C"), "A")
    assert closure == frozenset(("A", "C", "D"))
    assert d_separated(graph, "G", "I", closure)
    assert functional_conditioning_closure(graph, ("D",), "A") == frozenset(("A",))


def test_chen_darwiche_figure_3_requires_hidden_functional_assumption():
    graph = _dag("ABXY", [("A", "B"), ("B", "X"), ("B", "Y"), ("X", "Y")])
    visible = ("A", "X", "Y")
    ordinary = latent_projection(graph, visible)
    functional = functional_latent_projection(graph, visible, "B")
    assert ordinary.topology.bidirected == frozenset((("X", "Y"),))
    assert not functional.topology.bidirected
    assert functional.topology.directed == frozenset((("A", "X"), ("A", "Y"), ("X", "Y")))
    assert isinstance(identify_causal_effect(ordinary, outcomes="Y", interventions="X"), NonIdentifiedEffect)
    assert isinstance(identify_effect_with_hidden_functional_variables(
        graph, outcomes="Y", interventions="X", observed=visible, functional="B",
    ), IdentifiedEffect)


def test_chen_darwiche_figure_4_functional_projection_removes_only_one_arc():
    graph = _dag(("U1", "U2", "U3", "A", "B", "D", "E", "C", "X", "F", "Y"), [
        ("U1", "A"), ("U1", "C"), ("U2", "A"), ("U2", "Y"), ("U3", "C"), ("U3", "X"),
        ("A", "B"), ("A", "Y"), ("B", "D"), ("B", "E"), ("D", "C"), ("D", "F"),
        ("E", "Y"), ("C", "X"), ("X", "F"), ("F", "Y"),
    ])
    observed = ("A", "B", "C", "F", "X", "Y")
    ordinary = latent_projection(graph, observed)
    functional = functional_latent_projection(graph, observed, ("D", "E"))
    assert functional.topology.directed == ordinary.topology.directed
    assert ordinary.topology.bidirected - functional.topology.bidirected == {("C", "F")}
    assert functional.topology.bidirected.issubset(ordinary.topology.bidirected)
    assert isinstance(identify_causal_effect(ordinary, outcomes="Y", interventions="X"), NonIdentifiedEffect)
    assert isinstance(identify_effect_with_hidden_functional_variables(
        graph, outcomes="Y", interventions="X", observed=observed, functional=("E", "D"),
    ), IdentifiedEffect)


def test_observed_functional_variable_is_outside_corollary_14():
    graph = _dag("AXY", [("A", "X"), ("X", "Y")])
    with pytest.raises(IdentificationDomainError, match="hidden"):
        functional_latent_projection(graph, ("A", "X", "Y"), "X")
