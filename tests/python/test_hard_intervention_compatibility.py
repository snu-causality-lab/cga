import pytest

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph, DAG, EndpointMarkedGraph, Mark, MaximalAncestralGraph,
)
from causal_graph_algorithms.errors import GraphValidationError
from causal_graph_algorithms.hard_intervention_compatibility import (
    find_hard_intervention_regime_mismatches, hard_intervention_marginal_mag,
)


def _mag(nodes, text=""):
    edges = EndpointMarkedGraph.from_text(text).edges if text else ()
    return MaximalAncestralGraph.from_graph(EndpointMarkedGraph(nodes=nodes, edges=edges))


def test_overlapping_hard_regimes_distinguish_chain_and_fork():
    chain = DAG.from_text("A -> B; B -> C")
    fork = DAG.from_text("B -> A; B -> C")
    observational = _mag(("C", "A"), "A <-> C")
    interventional = _mag(("A", "B"))
    regimes = (((), observational), (("B",), interventional))
    assert find_hard_intervention_regime_mismatches(chain, regimes) == ()
    failure, = find_hard_intervention_regime_mismatches(fork, regimes)
    assert failure.regime_index == 1
    assert failure.targets == ("B",)
    assert failure.reference == interventional
    assert failure.implied.topology.edge("B", "A") == (Mark.TAIL, Mark.ARROW)


def test_hard_surgery_precedes_marginalization_and_cuts_both_edges_of_a_bow():
    graph = AcyclicDirectedBidirectedGraph.from_text("A -> B; A <-> B; B -> C")
    assert hard_intervention_marginal_mag(
        graph, ("A", "C"),
    ).topology.edge("A", "C") == (Mark.TAIL, Mark.ARROW)
    regime = hard_intervention_marginal_mag(graph, ("A", "B", "C"), targets="B")
    assert regime.topology.edge("A", "B") is None
    assert regime.topology.edge("B", "C") == (Mark.TAIL, Mark.ARROW)
    assert hard_intervention_marginal_mag(graph, ("A", "C"), targets="B").topology.edges == ()
    with pytest.raises(GraphValidationError):
        hard_intervention_marginal_mag(graph, ("A", "missing"))


def test_regime_mismatches_report_markov_equivalence_and_all_failed_indices():
    chain = DAG.from_text("A -> B; B -> C")
    collider = _mag(("A", "B", "C"), "A -> B; C -> B")
    empty = _mag(("A", "B", "C"))
    issues = find_hard_intervention_regime_mismatches(chain, (((), collider), ((), empty)))
    assert tuple(issue.regime_index for issue in issues) == (0, 1)
    assert issues[0].implied.topology.edge("B", "C") == (Mark.TAIL, Mark.ARROW)
    with pytest.raises(GraphValidationError):
        find_hard_intervention_regime_mismatches(chain, (((), chain),))
    with pytest.raises(GraphValidationError):
        find_hard_intervention_regime_mismatches(chain, (("missing", empty),))


def test_graphical_compatibility_can_project_a_regime_with_an_unmeasured_target():
    chain = DAG.from_text("A -> B; B -> C")
    empty = _mag(("A", "C"))
    related = _mag(("A", "C"), "A -> C")
    failure, = find_hard_intervention_regime_mismatches(chain, (("B", empty), ("B", related)))
    assert failure.regime_index == 1
    assert failure.implied == empty
