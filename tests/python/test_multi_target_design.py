from itertools import permutations
from math import log

import pytest

from causal_graph_algorithms import CPDAG, EndpointMarkedGraph
from causal_graph_algorithms.multi_target_design import greedy_entropy_intervention_design
from causal_graph_algorithms.active_design import PerfectInterventionState
from causal_graph_algorithms.errors import GraphValidationError


def _triangle():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; A --- C; B --- C"))
    return PerfectInterventionState.from_cpdag(graph)


def test_exact_entropy_matches_brute_force_signatures():
    state = _triangle()
    pool = (("A", "B"), ("A",), ("C",))
    design = greedy_entropy_intervention_design(
        state, budget=2, max_target_size=2, candidate_targets=pool,
    )
    assert design.targets == (pool[0], pool[1])
    signatures = set()
    for order in permutations(("A", "B", "C")):
        arrows = tuple((a, b) for a, b in permutations(order, 2) if order.index(a) < order.index(b))
        signatures.add(tuple(
            frozenset((a, b) for a, b in arrows if (a in target) != (b in target))
            for target in design.targets
        ))
    assert len(signatures) == 6
    assert design.entropy == pytest.approx(log(6))


def test_entropy_design_respects_budget_and_target_size():
    state = _triangle()
    assert greedy_entropy_intervention_design(state, budget=0, max_target_size=1).targets == ()
    design = greedy_entropy_intervention_design(state, budget=2, max_target_size=1)
    assert len(design.targets) == 2
    assert all(len(target) == 1 for target in design.targets)
    with pytest.raises(GraphValidationError):
        greedy_entropy_intervention_design(state, budget=1, max_target_size=1, candidate_targets=(("A", "B"),))
    with pytest.raises(GraphValidationError):
        greedy_entropy_intervention_design(state, budget=True, max_target_size=1)
