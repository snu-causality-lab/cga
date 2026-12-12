from fractions import Fraction
from itertools import combinations, product

import pytest

from causal_graph_algorithms import (
    CPDAG,
    DAG,
    DirectedBidirectedGraph,
    EndpointMarkedGraph,
    GraphValidationError,
    Mark,
    PDAG,
    SearchBudgetExceeded,
)
from causal_graph_algorithms.active_design import (
    PerfectInterventionState,
    choose_singleton_intervention,
    count_interventional_dags,
    greedy_singleton_design,
    score_single_interventions,
)


def line_graph(*lines):
    return CPDAG.from_graph(EndpointMarkedGraph(
        nodes=tuple(sorted({vertex for edge in lines for vertex in edge})),
        edges=((left, Mark.TAIL, right, Mark.TAIL) for left, right in lines),
    ))


def tiny_dags(graph):
    topology = graph.topology
    lines = [(a, b) for a, am, b, bm in topology.edges if am is bm is Mark.TAIL]
    fixed = [(a, b) if am is Mark.TAIL else (b, a)
             for a, am, b, bm in topology.edges if am is not bm]
    skeleton = {frozenset((a, b)) for a, _, b, _ in topology.edges}

    def colliders(arrows):
        return {(frozenset((a, b)), v) for a, v in arrows for b, w in arrows
                if v == w and a != b and frozenset((a, b)) not in skeleton}

    for reverse in product((False, True), repeat=len(lines)):
        arrows = (*fixed, *((b, a) if flip else (a, b)
                            for (a, b), flip in zip(lines, reverse)))
        if colliders(arrows) != colliders(fixed):
            continue
        try:
            yield DAG.from_graph(DirectedBidirectedGraph(nodes=topology.nodes, directed=arrows))
        except GraphValidationError:
            pass


def cut_skeleton(dag, targets):
    return frozenset(frozenset((a, b)) for a, b in dag.topology.directed if b not in targets)


def test_he_geng_figure_3_and_tables_3_to_6():
    state = PerfectInterventionState.from_cpdag(line_graph(
        ("V1", "V2"), ("V1", "V3"), ("V2", "V3"),
        ("V2", "V4"), ("V3", "V4"), ("V4", "V5"),
    ))
    assert state.dag_count == 12
    assert sorted(outcome.dag_count for outcome in state.partition(("V1",))) == [1, 1, 2, 8]
    assert sorted(outcome.dag_count for outcome in state.partition(("V4",))) == [1, 1, 2, 2, 6]
    scores = score_single_interventions(state)
    assert [score.worst_remaining_dags for score in scores] == [8, 3, 3, 6, 10]
    # Table 5 prints 1.3480; its enumerated masses give 1.3580.
    assert [score.entropy for score in scores] == pytest.approx(
        [0.9831, 1.7046, 1.7046, 1.3580, 0.4506], abs=5e-5,
    )
    assert choose_singleton_intervention(state, criterion="minimax") == "V2"
    assert choose_singleton_intervention(state, criterion="entropy") == "V2"


def test_he_geng_table_7_counts_include_the_intervened_node_as_root():
    state = PerfectInterventionState.from_cpdag(line_graph(
        ("V3", "V1"), ("V1", "V2"), ("V2", "V4"),
    ))
    assert state.dag_count == 4
    assert sorted(outcome.dag_count for outcome in state.partition(("V1",))) == [1, 1, 2]
    assert sorted(outcome.dag_count for outcome in state.partition(("V3",))) == [1, 3]


def test_opt_single_figure_3_uses_only_previous_cut_outcomes():
    state = PerfectInterventionState.from_cpdag(line_graph(
        ("1", "2"), ("2", "3"), ("3", "4"), ("3", "5"),
        ("5", "6"), ("5", "7"), ("5", "8"), ("5", "9"),
    ))
    assert [score.worst_unoriented_edges for score in score_single_interventions(state)] == [
        7, 6, 4, 7, 3, 7, 7, 7, 7,
    ]
    assert choose_singleton_intervention(state, criterion="opt_single") == "5"
    state = state.observe(("5",), ((("3", "5"), ("5", "6"), ("5", "7"),
                                   ("5", "8"), ("5", "9")),))
    assert choose_singleton_intervention(state, criterion="opt_single") == "2"
    state = state.observe(("2",), ((("3", "2"), ("2", "1")),))
    assert choose_singleton_intervention(state, criterion="opt_single") == "3"
    state = state.observe(("3",), ((("4", "3"), ("3", "2"), ("3", "5")),))
    assert state.dag_count == 1
    assert choose_singleton_intervention(state, criterion="opt_single") is None


def test_partition_and_i_mec_count_agree_with_independent_orientations():
    graph = line_graph(("a", "b"), ("a", "c"), ("b", "c"), ("c", "d"))
    state = PerfectInterventionState.from_cpdag(graph)
    representatives = tuple(tiny_dags(graph))
    assert {frozenset(dag.topology.directed) for dag in state.iter_compatible_dags()} == {
        frozenset(dag.topology.directed) for dag in representatives
    }
    for targets in ((), ("a",), ("a", "b"), (("a", "b"),), (("a", "b"), ("c", "d"))):
        regimes = tuple(frozenset((target,) if isinstance(target, str) else target)
                        for target in targets)
        outcomes = state.partition(targets)
        direct_groups = {}
        for dag in representatives:
            signature = tuple(cut_skeleton(dag, regime) for regime in regimes)
            direct_groups.setdefault(signature, []).append(dag)
        assert sorted(outcome.dag_count for outcome in outcomes) == sorted(
            len(group) for group in direct_groups.values()
        )
        for outcome in outcomes:
            observed = state.observe(targets, outcome.cut_orientations)
            assert observed.essential_graph == outcome.essential_graph
            assert observed.dag_count == outcome.dag_count
            joint_result = tuple(frozenset(edges) for edges in outcome.cut_orientations)
            group = next(group for group in direct_groups.values() if joint_result == tuple(
                frozenset((a, b) for a, b in group[0].topology.directed
                          if (a in regime) != (b in regime))
                for regime in regimes
            ))
            arrows = [set(dag.topology.directed) for dag in group]
            unanimous = set.intersection(*arrows)
            assert {(a, b) if am is Mark.TAIL else (b, a)
                    for a, am, b, bm in outcome.essential_graph.topology.edges
                    if am is not bm} == unanimous
        for dag in representatives:
            signature = tuple(cut_skeleton(dag, regime) for regime in regimes)
            assert count_interventional_dags(dag, ((), *regimes)) == len(direct_groups[signature])


def test_wienobst_figure_3_interventional_class_sizes():
    graph = line_graph(("1", "2"), ("1", "3"), ("2", "3"), ("2", "4"), ("3", "4"))
    state = PerfectInterventionState.from_cpdag(graph)
    observed_sizes = {
        frozenset(outcome.cut_orientations[0]): outcome.dag_count
        for outcome in state.partition(("1",))
    }
    assert observed_sizes == {
        frozenset({("3", "1"), ("1", "2")}): 1,
        frozenset({("1", "3"), ("2", "1")}): 1,
        frozenset({("1", "3"), ("1", "2")}): 2,
        frozenset({("3", "1"), ("2", "1")}): 6,
    }
    counts = {}
    for dag in tiny_dags(graph):
        signature = frozenset(edge for edge in dag.topology.directed if "1" in edge)
        counts[signature] = count_interventional_dags(dag, ((), "1"))
    assert counts == observed_sizes


def test_same_experiments_in_two_target_encodings_give_different_gains():
    state = PerfectInterventionState.from_cpdag(line_graph(("a", "b")))
    assert len(state.partition(("a", "b"))) == 2
    assert len(state.partition((("a", "b"),))) == 1
    assert state.expected_new_orientations(("a", "b")) == 1
    assert state.expected_new_orientations((("a", "b"),)) == 0
    assert state.expected_new_orientations(()) == 0
    assert greedy_singleton_design(state, 2).targets == (("a",),)


def test_greedy_uses_exact_expectation_and_respects_the_budget():
    state = PerfectInterventionState.from_cpdag(line_graph(
        ("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"),
    ))
    assert state.expected_new_orientations(("b",)) == Fraction(14, 5)
    design = greedy_singleton_design(state, 2)
    assert design.targets == (("c",), ("a",))
    assert design.expected_new_orientations == Fraction(18, 5)
    assert max(state.expected_new_orientations(pair) for pair in combinations(state.nodes, 2)) == 4
    assert greedy_singleton_design(state, 0).targets == ()


def test_entropy_ties_use_exact_block_sizes():
    # u's length-four branch and v's four length-two branches contribute
    # equal products of powers. The reported floating scores can differ.
    paths = (
        "v --- z", "z --- u", "z --- t1 --- t2", "u --- a1 --- a2 --- a3 --- a4",
        "u --- b1", "u --- b2", "u --- b3", "u --- b4",
        "v --- c1 --- c2", "v --- d1 --- d2", "v --- e1 --- e2", "v --- f1 --- f2",
    )
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("; ".join(paths)))
    state = PerfectInterventionState.from_cpdag(graph)
    assert state.dag_count == 21
    assert choose_singleton_intervention(state, criterion="entropy") == "v"


def test_rejects_invalid_states_targets_and_observations():
    graph = line_graph(("a", "b"), ("b", "c"))
    with pytest.raises(SearchBudgetExceeded):
        PerfectInterventionState.from_cpdag(graph, max_dags=2)
    with pytest.raises((TypeError, ValueError)):
        PerfectInterventionState.from_cpdag(PDAG.from_graph(graph.topology))
    state = PerfectInterventionState.from_cpdag(graph, max_dags=3)
    with pytest.raises(ValueError):
        state.partition("b")
    with pytest.raises(ValueError):
        state.partition(("missing",))
    with pytest.raises(ValueError):
        state.observe(("b",), ((("b", "a"),),))
    with pytest.raises(ValueError):
        greedy_singleton_design(state, -1)
