"""Correa and Bareinboim (2020), Figure 3 and Rule 2."""

import pytest

from causal_graph_algorithms.directed_bidirected import (
    AcyclicDirectedBidirectedGraph,
    DirectedBidirectedGraph,
)
from causal_graph_algorithms.errors import GraphValidationError
from causal_graph_algorithms.stochastic_interventions import stochastic_rule_two_checks


def _graph(directed, bidirected):
    return AcyclicDirectedBidirectedGraph.from_graph(
        DirectedBidirectedGraph(
            nodes=("R", "W", "X", "Z", "Y", "sx", "sz"),
            directed=directed,
            bidirected=bidirected,
        )
    )


def test_figure_three_target_and_atomic_rule_two():
    target = _graph(
        [("R", "X"), ("X", "Z"), ("Z", "Y"), ("sx", "X")],
        [("R", "W"), ("R", "Y"), ("W", "Z")],
    )
    target_with_atomic = _graph(
        [("R", "X"), ("Z", "Y"), ("sx", "X"), ("sz", "Z")],
        [("R", "W"), ("R", "Y")],
    )
    assert stochastic_rule_two_checks(
        target, target_with_atomic, outcome="Y", changed="Z", given="R",
    ) == (True, True)


def test_figure_three_surrogate_needs_second_regime_and_conditioning_on_x():
    common_arrows = [("R", "X"), ("W", "X"), ("Z", "Y"), ("sz", "Z")]
    common_confounding = [("R", "W"), ("R", "Y"), ("X", "Y")]
    atomic = _graph(common_arrows, common_confounding)
    surrogate = _graph([*common_arrows, ("X", "Z")], common_confounding)
    assert stochastic_rule_two_checks(
        atomic, surrogate, outcome="Y", changed="Z", given=("R", "X"),
    ) == (True, True)
    assert stochastic_rule_two_checks(
        atomic, surrogate, outcome="Y", changed="Z", given="R",
    ) == (True, False)
    assert stochastic_rule_two_checks(
        surrogate, atomic, outcome="Y", changed="Z", given="R",
    ) == (False, True)


def test_rule_two_retains_bidirected_at_changed_target_and_cuts_outgoing_arrow():
    before = _graph([("Z", "Y")], [("Z", "Y")])
    after = _graph([("Z", "Y")], [])
    assert stochastic_rule_two_checks(
        before, after, outcome="Y", changed="Z",
    ) == (False, True)


def test_rule_two_rejects_changes_to_untargeted_equations():
    graph = _graph([], [])
    for incompatible in (_graph([("Z", "Y")], []), _graph([], [("X", "Y")])):
        with pytest.raises(GraphValidationError, match="outside the changed targets"):
            stochastic_rule_two_checks(graph, incompatible, outcome="Y", changed="Z")
