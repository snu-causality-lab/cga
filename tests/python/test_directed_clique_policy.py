import pytest

from causal_graph_algorithms import CPDAG, DAG, GraphValidationError, Mark
from causal_graph_algorithms.active_design import PerfectInterventionState
from causal_graph_algorithms.directed_clique_policy import (
    learn_dag_with_clique_policy,
    orient_directed_clique_graph,
)
from causal_graph_algorithms.directed_clique_tree import directed_clique_decomposition


def test_clique_marks_are_inferred_from_the_visible_intervention_state():
    dag = DAG.from_text("a -> b -> c")
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(dag))
    initial, = orient_directed_clique_graph(state)
    assert initial.edges == ((0, Mark.CIRCLE, 1, Mark.CIRCLE),)

    observed = state.observe(("a",), ((("a", "b"),),))
    learned, = orient_directed_clique_graph(observed)
    result = directed_clique_decomposition(dag)
    assert learned.cliques == result.cliques
    assert learned.edges == result.clique_graph_edges


def test_clique_centroid_policy_recovers_every_orientation_of_a_small_path():
    graph = CPDAG.from_dag(DAG.from_text("a -> b -> c -> d -> e"))
    state = PerfectInterventionState.from_cpdag(graph)
    for hidden_dag in state.iter_compatible_dags():
        calls = []

        def intervene(target):
            assert len(target) == 1
            assert target not in calls
            calls.append(target)
            return (edge for edge in hidden_dag.topology.directed if target[0] in edge)

        result = learn_dag_with_clique_policy(state, intervene)
        assert result.dag == hidden_dag
        assert tuple(calls) == result.clique_interventions + result.residual_interventions
        assert result.clique_interventions
        assert len(calls) <= 4


def test_single_clique_is_resolved_in_the_residual_phase():
    truth = DAG.from_text("b -> a; b -> c; a -> c")
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(truth))

    def intervene(target):
        return (edge for edge in truth.topology.directed if target[0] in edge)

    result = learn_dag_with_clique_policy(state, intervene)
    assert result.dag == truth
    assert not result.clique_interventions
    assert len(result.residual_interventions) == 2


def test_clique_policy_checks_comparability_and_exact_feedback():
    star = PerfectInterventionState.from_cpdag(
        CPDAG.from_dag(DAG.from_text("a -> b; a -> c; a -> d"))
    )
    assert orient_directed_clique_graph(star)
    with pytest.raises(GraphValidationError, match="intersection-incomparable"):
        learn_dag_with_clique_policy(star, lambda target: pytest.fail(f"Unexpected {target}"))

    line = PerfectInterventionState.from_cpdag(CPDAG.from_dag(DAG.from_text("a -> b -> c")))
    with pytest.raises(GraphValidationError, match="inconsistent"):
        learn_dag_with_clique_policy(line, lambda _: ())
