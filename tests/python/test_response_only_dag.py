from itertools import combinations

import pytest

from causal_graph_algorithms import CPDAG, DAG, EndpointMarkedGraph, GraphValidationError
from causal_graph_algorithms.response_only_dag import (
    group_response_only_dag_extensions, minimal_parental_backdoor_set,
)
from causal_graph_algorithms.separator_search import SearchBudgetExceeded

from .smucler_oracles import d_separated as literal_d_separated, valid_sets


def test_minimal_parental_backdoor_set_matches_literal_definition():
    examples = (
        "V -> X; Z -> X; Z -> Y; X -> Y",
        "V -> Z; Z -> X; Z -> Y; V -> X; X -> Y",
        "V -> X; Z -> X; X -> Y",
    )
    for graph_text in examples:
        graph = DAG.from_text(graph_text)
        nodes, arrows = graph.topology.nodes, graph.topology.directed
        parents = frozenset(left for left, right in arrows if right == "X")
        all_subsets = (frozenset(chosen) for k in range(len(parents) + 1)
                       for chosen in combinations(parents, k))
        admissible = valid_sets(nodes, arrows, "X", "Y", frozenset(nodes))
        expected = [
            parent_set for parent_set in all_subsets
            if parent_set in admissible and not any(
                literal_d_separated(nodes, arrows, (parent,), ("Y",),
                                    (parent_set - {parent}) | {"X"})
                for parent in parent_set
            )
        ]
        assert expected == [frozenset(minimal_parental_backdoor_set(graph, "X", "Y"))]
    assert minimal_parental_backdoor_set(DAG.from_text(examples[0]), "X", "Y") == ("Z",)


def test_response_extension_groups_separate_empty_adjustment_from_no_path():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("Z --- X; X --- Y"))
    groups = {group.minimal_parents: group for group in group_response_only_dag_extensions(graph, "X", "Y")}
    assert {signature: group.dag_count for signature, group in groups.items()} == {(): 2, None: 1}
    assert groups[()].common_incident_arrows == (("X", "Y"),)
    assert set(groups[None].common_incident_arrows) == {("Y", "X"), ("X", "Z")}


def test_response_extension_groups_keep_nonempty_parent_signature_and_check_budget():
    triangle = CPDAG.from_graph(EndpointMarkedGraph.from_text("X --- Y; X --- Z; Y --- Z"))
    assert {group.minimal_parents: group.dag_count
            for group in group_response_only_dag_extensions(triangle, "X", "Y", max_extensions=6)
            } == {None: 3, (): 2, ("Z",): 1}
    with pytest.raises(SearchBudgetExceeded):
        group_response_only_dag_extensions(triangle, "X", "Y", max_extensions=5)
    with pytest.raises(GraphValidationError):
        group_response_only_dag_extensions(triangle, "X", "X")
    with pytest.raises(GraphValidationError):
        minimal_parental_backdoor_set(DAG.from_text("Y -> X"), "X", "Y")
