from __future__ import annotations

import pytest

from causal_graph_algorithms.conditional_independence import SeparationCIOracle
from causal_graph_algorithms.directed_bidirected import DAG, DirectedBidirectedGraph
from causal_graph_algorithms.endpoint_marked import EndpointMarkedGraph, Mark
from causal_graph_algorithms.errors import GraphValidationError
from causal_graph_algorithms.intervention_structure_algorithms import (
    cyclic_markov_graph,
    interventional_context_dags_equivalent,
    known_target_igsp_edges,
    learn_causal_partition_graph,
    realize_soft_intervention_mag,
)
from causal_graph_algorithms.maximality import MaximalAncestralGraph
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def test_igsp_marks_interventional_covered_and_contradicting_separately() -> None:
    observational = DAG.from_text("A -> B; B -> C")
    under_a = DAG.from_graph(DirectedBidirectedGraph(nodes=("A", "B", "C"), directed=(("B", "C"),)))
    under_b = DAG.from_graph(DirectedBidirectedGraph(nodes=("A", "B", "C"), directed=(("A", "B"),)))

    def independent(regime: int, left: str, right: str) -> bool:
        return (regime, left, right) in {(0, "A", "B"), (1, "B", "C")}

    result = known_target_igsp_edges(observational, (("A", under_a), ("B", under_b)), independent)
    assert [(row.edge, row.intervention_covered, row.intervention_contradicting) for row in result] == [
        (("A", "B"), True, True), (("B", "C"), False, True),
    ]
    both = known_target_igsp_edges(observational, ((("A", "B"), observational),), independent)
    assert both[0].intervention_covered and not both[0].intervention_contradicting


def test_ccpg_keeps_unresolved_chain_and_recovers_collider_with_child() -> None:
    chain = DAG.from_text("A -> B -> C")
    partition = learn_causal_partition_graph(chain.topology.nodes, SeparationCIOracle(chain))
    assert partition.components == (("A", "B", "C"),)
    assert partition.arrows == ()

    collider = DAG.from_text("A -> B; C -> B; B -> D")
    oracle = SeparationCIOracle(collider)
    partition = learn_causal_partition_graph(collider.topology.nodes, oracle)
    assert partition.components == (("A",), ("C",), ("B",), ("D",))
    assert partition.arrows == ((0, 2), (1, 2), (2, 3))
    with pytest.raises(SearchBudgetExceeded):
        learn_causal_partition_graph(collider.topology.nodes, oracle, max_queries=0)


def test_i_mag_uses_hidden_bow_to_explain_non_target_context_adjacency() -> None:
    mag = MaximalAncestralGraph.from_graph(EndpointMarkedGraph.from_text("F -> X; X -> Y; F -> Y"))
    witness = realize_soft_intervention_mag(mag, ((), ("X",)), ("F",))
    assert witness is not None
    assert witness.transit_pairs == (("X", "Y"),)
    assert witness.graph.topology.directed == frozenset({("X", "Y")})
    assert witness.graph.topology.bidirected == frozenset({("X", "Y")})

    no_parent = MaximalAncestralGraph.from_graph(EndpointMarkedGraph.from_text("F -> X; F -> Y"))
    assert realize_soft_intervention_mag(no_parent, ((), ("X",)), ("F",)) is None
    with pytest.raises(SearchBudgetExceeded):
        realize_soft_intervention_mag(mag, ((), ("X",)), ("F",), max_states=1)


def test_cmag_virtual_edges_depend_on_cycle_and_common_child() -> None:
    graph = DirectedBidirectedGraph(nodes=("P", "A", "B", "Q"), directed=(
        ("P", "A"), ("A", "B"), ("B", "A"), ("Q", "B"),
    ))
    result = cyclic_markov_graph(graph)
    assert result.topology.edge("A", "B") == (Mark.TAIL, Mark.TAIL)
    assert result.topology.edge("P", "B") == result.topology.edge("Q", "A") == (Mark.TAIL, Mark.ARROW)
    assert result.virtual_v_structures == (("P", "A", "Q"), ("P", "B", "Q"))
    shared_child = DirectedBidirectedGraph(nodes=graph.nodes, directed=graph.directed | {("P", "B")})
    assert cyclic_markov_graph(shared_child).virtual_v_structures == ()
    with pytest.raises(GraphValidationError):
        cyclic_markov_graph(DirectedBidirectedGraph(nodes=("P", "Q"), bidirected=(("P", "Q"),)))


def test_context_dag_comparison_needs_one_regime_bijection_for_every_context() -> None:
    low = frozenset({("U", "0")})
    high = frozenset({("U", "1")})
    first = DAG.from_text("X -> Y")
    second = DAG.from_text("Y -> X")
    left = {low: first, high: first}
    equivalent = ({}, {low: "X", high: "X"}, {low: "Y", high: "Y"})
    crossed = ({}, {low: "X", high: "Y"}, {low: "Y", high: "X"})
    assert interventional_context_dags_equivalent(
        left, left, left_targets=equivalent, right_targets=tuple(reversed(equivalent)),
    )
    assert not interventional_context_dags_equivalent(left, left, left_targets=equivalent, right_targets=crossed)
    assert interventional_context_dags_equivalent(left, {low: second, high: first})
    assert not interventional_context_dags_equivalent(
        left, {low: second, high: first}, left_targets=equivalent, right_targets=equivalent,
    )
