import pytest

from causal_graph_algorithms.directed_bidirected import AcyclicDirectedBidirectedGraph
from causal_graph_algorithms.errors import GraphValidationError
from causal_graph_algorithms.identification import (
    IdentifiedEffect, NonIdentifiedEffect, identify_causal_effect,
)
from causal_graph_algorithms.periodic_causal_graph import periodic_admg_segment
from causal_graph_algorithms.subgraph import induced_subgraph


def test_jahn_figure_three_needs_a_preintervention_layer() -> None:
    template = {
        "rows": ("0", "1", "2"),
        "directed": (("0", "2", 1), ("1", "2", 1), ("2", "2", 1)),
        "bidirected": (("0", "1", 1), ("0", "2", 1), ("2", "2", 1)),
    }
    cut = periodic_admg_segment(**template, first=1, last=2)
    full = periodic_admg_segment(**template, first=0, last=2)
    assert len(cut.topology.nodes) == 6
    assert full.topology.has_directed("0@0", "2@1")
    assert full.topology.has_bidirected("0@0", "1@1")
    assert cut.district("1@1") == {"1@1"}

    assert isinstance(
        identify_causal_effect(cut, outcomes="2@2", interventions="1@1"), IdentifiedEffect,
    )
    answer = identify_causal_effect(full, outcomes="2@2", interventions="1@1")
    assert isinstance(answer, NonIdentifiedEffect)
    displayed = {"0@0", "1@1", "2@1", "2@2"}
    assert displayed <= set(answer.witness.outer_vertices)
    assert "2@2" in answer.witness.inner_vertices
    figure_hedge = AcyclicDirectedBidirectedGraph.from_graph(
        induced_subgraph(full.topology, displayed),
    )
    restricted = identify_causal_effect(
        figure_hedge, outcomes="2@2", interventions="1@1",
    )
    assert isinstance(restricted, NonIdentifiedEffect)
    assert set(restricted.witness.outer_vertices) == displayed
    assert set(restricted.witness.inner_vertices) == displayed - {"1@1"}


def test_segment_validates_contemporaneous_cycles_and_bad_lags() -> None:
    with pytest.raises(GraphValidationError):
        periodic_admg_segment(
            rows=("A", "B"), directed=(("A", "B", 0), ("B", "A", 0)), first=1, last=2,
        )
    with pytest.raises(GraphValidationError, match="lag"):
        periodic_admg_segment(rows=("A", "B"), directed=(("A", "B", -1),), first=1, last=2)
    clipped = periodic_admg_segment(
        rows=("A", "B"), directed=(("A", "B", 2),), first=1, last=2,
    )
    assert not clipped.topology.directed


def test_literal_all_treatment_hedge_is_not_the_id_obstruction() -> None:
    graph = periodic_admg_segment(
        rows=("X", "W", "Y"), first=0, last=0,
        directed=(("X", "Y", 0),), bidirected=(("X", "Y", 0),),
    )
    result = identify_causal_effect(graph, outcomes="Y@0", interventions=("X@0", "W@0"))
    assert isinstance(result, NonIdentifiedEffect)
    assert result.witness.outer_vertices == ("X@0", "Y@0")
    assert result.witness.interventions == ("X@0", "W@0")
