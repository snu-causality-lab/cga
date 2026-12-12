from itertools import combinations, product

import pytest

from causal_graph_algorithms import (
    BackgroundKnowledge, CPDAG, DAG, DirectedBidirectedGraph, EndpointMarkedGraph,
    Mark, NoConsistentExtension, PDAG, find_consistent_dag_extension,
)
from causal_graph_algorithms.errors import GraphValidationError
from causal_graph_algorithms.graph_learning_tools import (
    ParentAdjustmentFailure,
    covered_edge_reversal_path,
    find_incremental_dag_extension,
    ida_parent_sets_with_knowledge,
    interventional_ancestry_coarsening,
    parent_adjustment_identification_distance,
)
from causal_graph_algorithms.pdag import PDAGDomainError
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def _dag(nodes, arrows=()):
    return DAG.from_graph(DirectedBidirectedGraph(nodes=nodes, directed=arrows))


def test_incremental_extension_matches_reference_on_three_vertices():
    nodes = tuple("ABC")
    pairs = tuple(combinations(nodes, 2))
    choices = (None, (Mark.TAIL, Mark.TAIL), (Mark.TAIL, Mark.ARROW), (Mark.ARROW, Mark.TAIL))
    for marks in product(choices, repeat=len(pairs)):
        try:
            pdag = PDAG.from_graph(EndpointMarkedGraph(nodes=nodes, edges=(
                (a, m[0], b, m[1]) for (a, b), m in zip(pairs, marks, strict=True) if m is not None
            )))
        except PDAGDomainError:
            continue
        assert find_incremental_dag_extension(pdag) == find_consistent_dag_extension(pdag)


def test_incremental_extension_shields_sinks_and_rejects_a_chordless_square():
    cycle = "A --- B; B --- C; C --- D; D --- A"
    bad = PDAG.from_graph(EndpointMarkedGraph.from_text(cycle))
    result = find_incremental_dag_extension(bad)
    assert isinstance(result, NoConsistentExtension)
    assert result.graph == bad and result.reason == "input_unextendable"
    good = PDAG.from_graph(EndpointMarkedGraph.from_text(f"{cycle}; A --- C"))
    assert find_incremental_dag_extension(good) == find_consistent_dag_extension(good)
    with pytest.raises(PDAGDomainError):
        find_incremental_dag_extension(bad.topology)


def test_covered_reversal_path_is_shortest_and_every_step_stays_in_the_class():
    source = _dag(tuple("ABCD"), (("A", "B"), ("B", "C"), ("B", "D"), ("C", "D")))
    target = _dag(tuple("DBAC"), (("B", "A"), ("C", "B"), ("D", "B"), ("D", "C")))
    path = covered_edge_reversal_path(source, target)
    assert len(path) == len(source.topology.directed - target.topology.directed)
    arrows = set(source.topology.directed)
    for left, right in path:
        assert {a for a, b in arrows if b == right} == {
            a for a, b in arrows if b == left
        } | {left}
        arrows.remove((left, right))
        arrows.add((right, left))
        assert CPDAG.from_dag(_dag(tuple("ABCD"), arrows)) == CPDAG.from_dag(source)
    assert arrows == target.topology.directed
    assert covered_edge_reversal_path(source, source) == ()
    with pytest.raises(GraphValidationError):
        covered_edge_reversal_path(source, _dag(tuple("ABCD")))


def test_parent_adjustment_identification_distance_is_directional():
    forward = DAG.from_text("X -> Y")
    empty = _dag(("Y", "X"))
    assert parent_adjustment_identification_distance(forward, empty).failures == (
        ParentAdjustmentFailure("Y", "X", "adjustment", ()),
    )
    assert parent_adjustment_identification_distance(empty, forward).count == 0

    confounded = DAG.from_text("Z -> X; Z -> Y; X -> Y")
    omitted = _dag(("X", "Y", "Z"), (("X", "Y"),))
    distance = parent_adjustment_identification_distance(confounded, omitted, pairs=(("X", "Y"),))
    assert distance.failures == (ParentAdjustmentFailure("X", "Y", "adjustment", ()),)
    with pytest.raises(GraphValidationError):
        parent_adjustment_identification_distance(confounded, omitted, pairs=(("X", "X"),))


def test_parent_aid_distinguishes_a_guessed_parent_from_a_guessed_non_descendant():
    truth = DAG.from_text("Y -> X")
    empty = _dag(("X", "Y"))
    # Example 2 uses f(y | x) for the empty guess, even though it entails
    # a null effect. This identifying formula fails under Y -> X.
    assert parent_adjustment_identification_distance(truth, empty, pairs=(("X", "Y"),)).failures == (
        ParentAdjustmentFailure("X", "Y", "adjustment", ()),
    )
    reverse = DAG.from_text("X -> Y")
    assert parent_adjustment_identification_distance(truth, reverse, pairs=(("Y", "X"),)).failures == (
        ParentAdjustmentFailure("Y", "X", "marginal", ()),
    )


def test_parent_aid_cpdag_uses_amenability():
    ambiguous = CPDAG.from_graph(EndpointMarkedGraph.from_text("X --- Y"))
    empty = CPDAG.from_dag(_dag(("X", "Y")))
    assert parent_adjustment_identification_distance(ambiguous, ambiguous).count == 0
    result = parent_adjustment_identification_distance(empty, ambiguous)
    assert result.failures == (
        ParentAdjustmentFailure("X", "Y", "unidentified", ()),
        ParentAdjustmentFailure("Y", "X", "unidentified", ()),
    )
    assert parent_adjustment_identification_distance(ambiguous, empty).count == 2
    assert parent_adjustment_identification_distance(DAG.from_text("X -> Y"), ambiguous).count == 2


def test_fang_he_figure2_excludes_one_local_candidate():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text(
        "D --- A; D --- X; A --- X; A --- B; A --- C; X --- B; X --- C; "
        "B --- C; B -> Y; C -> Y; E -> Y",
    ))
    expected = {frozenset(parents) for parents in (("C",), ("B", "C"), ("A", "B", "C"))}
    assert ida_parent_sets_with_knowledge(graph, "X", nonancestors=(("A", "Y"), ("X", "C"))) == expected
    assert ida_parent_sets_with_knowledge(
        graph, "X", knowledge=BackgroundKnowledge(required=(("C", "X"),)),
        nonancestors=(("A", "Y"),),
    ) == expected


def test_ida_knowledge_constraints_and_budget_have_distinct_results():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; B --- C"))
    assert ida_parent_sets_with_knowledge(
        graph, "B", nonancestors=(("A", "C"),), max_extensions=3,
    ) == {frozenset(), frozenset({"C"})}
    assert ida_parent_sets_with_knowledge(
        graph, "B", knowledge=BackgroundKnowledge(required=(("A", "B"),)),
        nonancestors=(("A", "C"),), max_extensions=1,
    ) == set()
    with pytest.raises(SearchBudgetExceeded):
        ida_parent_sets_with_knowledge(graph, "B", max_extensions=1)
    with pytest.raises(PDAGDomainError):
        ida_parent_sets_with_knowledge(graph, "B", nonancestors=(("A", "missing"),))


def test_interventional_ancestry_coarsening_uses_reflexive_ancestor_signatures():
    graph = DAG.from_text("X -> A; A -> B; X -> C")
    first = interventional_ancestry_coarsening(graph, ((), ("A",)))
    assert first.clusters == (("X", "C"), ("A", "B"))
    assert first.intervened_ancestors == ((), ("A",))
    assert first.edges == ((0, 1),)
    second = interventional_ancestry_coarsening(graph, (("B", "A"),))
    assert second.clusters == (("X", "C"), ("A",), ("B",))
    assert second.intervened_ancestors == ((), ("A",), ("A", "B"))
    assert second.edges == ((0, 1), (1, 2))
    assert interventional_ancestry_coarsening(graph, ()).clusters == (graph.topology.nodes,)
    assert interventional_ancestry_coarsening(_dag(()), ()).clusters == ()
    with pytest.raises(GraphValidationError):
        interventional_ancestry_coarsening(graph, (("unknown",),))
