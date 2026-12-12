from itertools import combinations

import pytest

from causal_graph_algorithms import DAG, GraphValidationError, dag_intervention_markov_equivalent
from causal_graph_algorithms.general_intervention_equivalence import general_intervention_markov_equivalent


def test_yang_example_3_13_uses_unions_without_an_observational_regime():
    left = DAG.from_text("X1 -> X2")
    right = DAG.from_text("X2 -> X1")
    targets = ({"X1"}, {"X2"})

    assert general_intervention_markov_equivalent(left, right, targets=targets)
    assert not dag_intervention_markov_equivalent(left, right, targets)
    assert not general_intervention_markov_equivalent(left, right, targets=(*targets, ()))


def test_yang_corollary_3_12_with_observation_and_collision_safe_names():
    dags = tuple(map(DAG.from_text, (
        "__F0 -> A; A -> B",
        "__F0 <- A; A -> B",
        "__F0 <- A; A <- B",
        "__F0 -> A; A <- B",
    )))
    for left, right in combinations(dags, 2):
        for target in ("__F0", "A", "B"):
            regimes = ((), target)
            assert general_intervention_markov_equivalent(left, right, targets=iter(regimes)) == (
                dag_intervention_markov_equivalent(left, right, regimes)
            )


def test_general_intervention_equivalence_validates_conservativity_and_labels():
    dag = DAG.from_text("A -> B")
    for targets in ((), ("A",), "A", ((), "missing")):
        with pytest.raises(GraphValidationError):
            general_intervention_markov_equivalent(dag, dag, targets=targets)
