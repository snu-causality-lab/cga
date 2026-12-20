"""Wang–Zhou (NeurIPS 2021), Algorithm 2 exact-feedback examples."""

import pytest

from causal_graph_algorithms import (
    ClosedPAG,
    EndpointMarkedGraph,
    GraphValidationError,
    Mark,
    MaximalAncestralGraph,
    SearchBudgetExceeded,
    ResponseOnlyFeedback,
    run_response_only_acic,
)


def _pag(text):
    return ClosedPAG.from_mag(MaximalAncestralGraph.from_graph(EndpointMarkedGraph.from_text(text)))


def test_no_effect_orients_the_first_mark_and_removes_response_ancestry():
    calls = []

    def observe(treatment, conditioning_sets):
        calls.append((treatment, conditioning_sets))
        return ResponseOnlyFeedback("no_directed_effect")

    result = run_response_only_acic(_pag("X -> T; T -> Y"), "Y", observe)
    assert [target for target, _ in calls] == ["T"]
    assert result.refinement.edge("T", "Y")[0] is Mark.ARROW
    assert result.refinement.edge("T", "X") == (Mark.TAIL, Mark.ARROW)
    assert [step.treatment for step in result.steps] == ["T"]
    # The two admissible no-collider MAGs have Y -> T or Y <-> T, and T -> X.
    assert result.steps[0].compatible_mags == 2
    assert result.remaining_treatments == ()


def test_matching_empty_conditioning_learns_pure_effect_arrow():
    calls = []

    def observe(treatment, conditioning_sets):
        calls.append((treatment, conditioning_sets))
        return ResponseOnlyFeedback("matched", ())

    result = run_response_only_acic(_pag("X -> Y"), "Y", observe)
    assert calls == [("X", ((),))]
    assert result.refinement.edge("X", "Y") == (Mark.TAIL, Mark.ARROW)
    assert result.pure_edges == (("X", "Y"),)
    assert result.steps[0].compatible_mags == 1


def test_gbc_failure_is_recorded_and_never_rerun():
    result = run_response_only_acic(
        _pag("X -> Y"), "Y", lambda *_: ResponseOnlyFeedback("gbc_failure")
    )
    assert len(result.steps) == 1
    assert result.steps[0].feedback.status == "gbc_failure"
    assert result.refinement.edge("X", "Y") == (Mark.TAIL, Mark.ARROW)
    assert result.pure_edges == ()
    assert result.remaining_treatments == ()


def test_budget_and_contradictory_conditioning():
    pag = _pag("X -> Y; Z")
    result = run_response_only_acic(pag, "Y", lambda *_: pytest.fail("zero budget"), budget=0)
    assert result.remaining_treatments == ("X",)
    with pytest.raises(GraphValidationError, match="compatible"):
        run_response_only_acic(pag, "Y", lambda *_: ResponseOnlyFeedback("matched", ("Z",)))


def test_appendix_f_figure_five_first_intervention():
    pag = _pag("X <-> T; X -> A; X -> S; X -> Y; T -> S; Y -> A; S -> Y")
    assert all(a is b is Mark.CIRCLE for _, a, _, b in pag.topology.edges)

    def observe(treatment, conditioning_sets):
        assert treatment == "X"
        assert ("T",) in conditioning_sets
        return ResponseOnlyFeedback("matched", ("T",))

    result = run_response_only_acic(pag, "Y", observe, budget=1)
    assert result.refinement.edge("X", "T")[0] is Mark.ARROW
    assert result.refinement.edge("X", "Y") == (Mark.TAIL, Mark.ARROW)
    assert ("X", "Y") in result.pure_edges
    assert "X" not in result.remaining_treatments


def test_unresolved_response_budget_and_invalid_feedback():
    pag = _pag("X -> Y")
    with pytest.raises(SearchBudgetExceeded, match="max_purity_states"):
        run_response_only_acic(pag, "Y", lambda *_: pytest.fail("resource limit"), max_purity_states=0)
    with pytest.raises(GraphValidationError, match="status"):
        ResponseOnlyFeedback("no_effect")
    with pytest.raises(GraphValidationError, match="matched"):
        ResponseOnlyFeedback("no_directed_effect", ("X",))
