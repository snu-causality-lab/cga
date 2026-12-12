import pytest

from causal_graph_algorithms import EndpointMarkedGraph, GraphValidationError, Mark
from causal_graph_algorithms.joint_causal_inference import jci123_context_skeleton, jci123_direct_targets


def test_jci123_context_constraints_keep_system_edges_unoriented():
    skeleton = EndpointMarkedGraph.from_text("X o-o C1; C2 o-o Y; X o-o Y")
    graph = jci123_context_skeleton(skeleton, context=("C1", "C2"))

    assert graph.edge("C1", "C2") == (Mark.ARROW, Mark.ARROW)
    assert graph.edge("C1", "X") == graph.edge("C2", "Y") == (Mark.TAIL, Mark.ARROW)
    assert graph.edge("X", "Y") == (Mark.CIRCLE, Mark.CIRCLE)
    assert graph.edge("C1", "Y") is None


def test_jci_figure_44_does_not_treat_every_context_arrow_as_direct():
    graph = EndpointMarkedGraph.from_text("C -> X1; C -> X2; X1 o-o X2; D")
    readout, = jci123_direct_targets(graph, context="C")

    assert readout.context == "C"
    assert readout.confirmed_targets == ()
    assert readout.confirmed_non_targets == ("D",)
    assert readout.unresolved == ("X1", "X2")


def test_jci_definite_target_and_invalid_no_selection_input():
    graph = EndpointMarkedGraph.from_text("C -> X; Y")
    readout, = jci123_direct_targets(graph, context="C")
    assert readout.confirmed_targets == ("X",)
    assert readout.confirmed_non_targets == ("Y",)
    assert not readout.unresolved
    with pytest.raises(GraphValidationError, match="selection"):
        jci123_direct_targets(EndpointMarkedGraph.from_text("C -> X; Y --- Z"), context="C")


def test_jci_proposition_42_uses_external_visibility_at_a_context_neighbor():
    visible = EndpointMarkedGraph.from_text("K -> A; K -> B; A -> B; P -> A")
    readout, = jci123_direct_targets(visible, context="K")
    assert readout.confirmed_targets == ("A", "B")
    assert readout.confirmed_non_targets == ("P",)

    shielded = EndpointMarkedGraph.from_text("K -> A; K -> B; A o-o B; P -> A; P -> B")
    uncertain, = jci123_direct_targets(shielded, context="K")
    assert uncertain.unresolved == ("A", "B")
    with pytest.raises(GraphValidationError, match="point from context to system"):
        jci123_direct_targets(EndpointMarkedGraph.from_text("A o-> K"), context="K")
