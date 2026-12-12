import pytest

from causal_graph_algorithms import DAG, EndpointMarkedGraph, Mark, d_separated_sets
from causal_graph_algorithms.conditional_independence import CIStatement
from causal_graph_algorithms.oracle_skeleton_search import (
    cdnod_oracle_skeleton,
    possible_dsep_candidates,
    refine_skeleton_with_possible_dsep,
    reduced_pc_oracle_skeleton,
)
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def _dag_oracle(graph):
    def oracle(statement):
        return d_separated_sets(graph, statement.left, statement.right, statement.given)
    return oracle


def test_reduced_pc_uses_global_small_separator():
    dag = DAG.from_text("B -> A; B -> C; B -> D; B -> E; A -> X; D -> X; C -> Y; E -> Y")
    result = reduced_pc_oracle_skeleton(dag.topology.nodes, _dag_oracle(dag), max_conditioning_size=1)
    assert result.separating_sets[frozenset(("X", "Y"))] == ("B",)
    assert result.skeleton.edge("X", "Y") is None
    assert result.skeleton.edge("A", "X") == (Mark.TAIL, Mark.TAIL)
    zero = reduced_pc_oracle_skeleton(dag.topology.nodes, _dag_oracle(dag), max_conditioning_size=0)
    assert zero.skeleton.edge("X", "Y") == (Mark.TAIL, Mark.TAIL)


def test_cdnod_uses_context_as_a_separator_and_reports_changing_modules():
    dag = DAG.from_text("C -> X; C -> Y; X -> Z")
    result = cdnod_oracle_skeleton(("X", "Y", "Z"), "C", _dag_oracle(dag))
    assert result.changing == ("X", "Y")
    assert result.graph.edge("C", "Z") is None
    assert result.graph.edge("X", "Y") is None
    assert result.graph.edge("C", "X") == (Mark.TAIL, Mark.TAIL)
    assert result.separating_sets[frozenset(("X", "Y"))] == ("C",)


def test_possible_dsep_traverses_colliders_and_triangles():
    graph = EndpointMarkedGraph.from_text("A o-> B; B <-> C; D o-> C; D o-o E; C o-o E; E o-o F")
    assert set(possible_dsep_candidates(graph, "A")) == {"B", "C", "D", "E"}
    assert possible_dsep_candidates(graph, "F") == ("E",)
    with pytest.raises(SearchBudgetExceeded):
        possible_dsep_candidates(graph, "A", max_states=1)


def test_possible_dsep_refinement_tests_non_neighbor_on_the_fixed_graph():
    graph = EndpointMarkedGraph.from_text("A o-o Y; A o-> B; B <-> C")
    result = refine_skeleton_with_possible_dsep(
        graph, lambda query: query == CIStatement("A", "Y", ("C",)),
    )
    assert result.skeleton.edge("A", "Y") is None
    assert result.skeleton.edge("B", "C") == (Mark.TAIL, Mark.TAIL)
    assert result.separating_sets[frozenset(("A", "Y"))] == ("C",)


def test_oracle_query_budget_is_not_a_partial_answer():
    with pytest.raises(SearchBudgetExceeded):
        cdnod_oracle_skeleton(("X",), "C", lambda _: False, max_queries=0)
    with pytest.raises(SearchBudgetExceeded):
        reduced_pc_oracle_skeleton(("X", "Y"), lambda _: False, max_conditioning_size=0, max_queries=0)
