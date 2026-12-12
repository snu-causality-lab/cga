import pytest

from causal_graph_algorithms import ClosedPAG, EndpointMarkedGraph, GraphValidationError, MaximalAncestralGraph
from causal_graph_algorithms.response_only_adjustment import (
    possible_response_adjustments,
    response_adjustment_for_mag,
)


def _mag(text):
    return MaximalAncestralGraph.from_graph(EndpointMarkedGraph.from_text(text))


def test_response_adjustment_checks_declared_edge_purity():
    mag = _mag("Z -> X; Z -> Y; X -> Y")
    impure = response_adjustment_for_mag(mag, "X", "Y")
    assert impure.status == "gbc_failure"
    pure = response_adjustment_for_mag(mag, "X", "Y", pure_edges=(("X", "Y"),))
    assert pure.status == "adjusted"
    assert pure.d_sep == ("Z",)
    assert pure.minimal_conditioning == (("Z",),)
    with pytest.raises(GraphValidationError):
        response_adjustment_for_mag(mag, "X", "Y", pure_edges=(("Y", "X"),))


def test_response_adjustments_enumerate_distinct_treatment_mark_choices():
    pag = ClosedPAG.from_mag(_mag("X -> Z; Z -> Y"))
    results = possible_response_adjustments(pag, "X", "Y", max_members=8)
    assert {row.status for row in results} == {"no_directed_effect", "gbc_failure"}
    refined = EndpointMarkedGraph.from_text("X -> Z; Z o-o Y")
    pure = possible_response_adjustments(
        pag, "X", "Y", refinement=refined, pure_edges=(("X", "Z"),), max_members=8,
    )
    assert pure
    assert all(row.status == "adjusted" and row.minimal_conditioning == ((),) for row in pure)


def test_wang_zhou_2021_figure_one_separates_d_sep_from_minimal_conditioning():
    common = "X <-> B; X -> Y; B -> Y"
    diagrams = (
        common + "; A -> X; A -> B; B <-> C; C <-> Y",
        common + "; A -> X; A -> B; C -> B; C -> Y",
        common + "; X -> A; B -> A; B <-> C; C <-> Y",
    )
    results = tuple(response_adjustment_for_mag(
        _mag(diagram), "X", "Y", pure_edges=(("X", "Y"),),
    ) for diagram in diagrams)
    assert all(row.status == "adjusted" for row in results)
    assert [set(row.d_sep) for row in results] == [{"A", "B"}, {"A", "B", "C"}, {"B"}]
    assert [row.minimal_conditioning for row in results] == [(("B",),), (("B", "C"),), (("B",),)]
