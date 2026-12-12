import pytest

from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, GraphValidationError
from causal_graph_algorithms.mixed_policy_graph import mixed_policy_redundancy, policy_induced_graph


def test_policy_graph_severs_bows_and_checks_action_and_context_witnesses():
    graph = AcyclicDirectedBidirectedGraph.from_text("D -> A -> Y; C -> Y; Z <-> A")
    scope = {"A": ("C", "Z"), "D": ()}
    policy_graph = policy_induced_graph(graph, scope)
    assert set(policy_graph.topology.directed) == {("A", "Y"), ("C", "Y"), ("C", "A"), ("Z", "A")}
    assert not policy_graph.topology.bidirected
    result = mixed_policy_redundancy(graph, reward="Y", scope=scope)
    assert result.redundant_actions == ("D",)
    assert result.redundant_contexts == (("A", "Z"),)
    assert not result.is_nonredundant
    assert mixed_policy_redundancy(graph, reward="Y", scope={"A": "C"}).is_nonredundant


def test_policy_scope_rejects_a_directed_cycle_and_reward_as_context():
    graph = AcyclicDirectedBidirectedGraph.from_text("A -> C -> Y")
    with pytest.raises(GraphValidationError):
        policy_induced_graph(graph, {"A": "C", "C": "A"})
    with pytest.raises(GraphValidationError):
        mixed_policy_redundancy(graph, reward="Y", scope={"A": "Y"})
