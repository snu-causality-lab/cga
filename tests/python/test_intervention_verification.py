"""Paper-level checks of atomic and off-target intervention verification."""

from fractions import Fraction
from itertools import combinations, product

import pytest

from causal_graph_algorithms import DAG, DirectedBidirectedGraph, GraphValidationError
from causal_graph_algorithms.intervention_verification import (
    covered_edges,
    find_minimum_atomic_verifying_set,
    find_optimal_off_target_verifying_policy,
    off_target_verification_coverage,
)
from causal_graph_algorithms.separator_search import SearchBudgetExceeded
from tests.python.oracles import has_topological_order


def _dag(nodes, arrows):
    return DAG.from_graph(DirectedBidirectedGraph(nodes=nodes, directed=arrows))


def _signature(nodes, arrows, intervention):
    cut = {(a, b) for a, b in arrows if b not in intervention}
    skeleton = {frozenset(edge) for edge in cut}
    v_structures = {
        (target, frozenset((a, b)))
        for target in nodes
        for a, b in combinations([source for source, sink in cut if sink == target], 2)
        if frozenset((a, b)) not in skeleton
    }
    return skeleton, v_structures


def _compatible_dags(nodes, arrows, regimes):
    return [
        candidate
        for candidate in map(frozenset, product(*((edge, edge[::-1]) for edge in arrows)))
        if has_topological_order(nodes, candidate)
        and all(
            _signature(nodes, candidate, intervention)
            == _signature(nodes, arrows, intervention)
            for intervention in ((), *regimes)
        )
    ]


def _minimum_verification(nodes, arrows, target_edges, costs, prior=()):
    candidates = _compatible_dags(nodes, arrows, prior)
    return min(
        sum((costs.get(v, 1) for v in chosen), Fraction())
        for size in range(len(nodes) + 1)
        for chosen in combinations(nodes, size)
        if all(
            target_edges <= candidate
            for candidate in candidates
            if all(
                _signature(nodes, candidate, (v,)) == _signature(nodes, arrows, (v,))
                for v in chosen
            )
        )
    )


def test_covered_edges_in_ordered_clique_and_prior_perfect_intervention():
    # Lemma 17(2), Choo–Shiragur–Bhattacharyya (NeurIPS 2022).
    graph = _dag(("D", "C", "B", "A"), tuple(combinations("ABCD", 2)))
    assert set(covered_edges(graph)) == {("A", "B"), ("B", "C"), ("C", "D")}
    assert find_minimum_atomic_verifying_set(graph).total_cost == 2
    design = find_minimum_atomic_verifying_set(
        graph,
        costs={"A": 1, "B": Fraction(1, 2), "C": 10, "D": Fraction(1, 3)},
        prior_targets=[{"B"}],
    )
    assert design.targets == ("D",)
    assert design.total_cost == Fraction(1, 3)


def test_subset_verification_can_use_an_ancestor_outside_target_edge():
    # Figure 1, Choo–Shiragur (AISTATS 2023), Theorem 7 replay.
    graph = _dag(
        tuple("abcdef"),
        (("a", "e"), ("a", "f"), ("b", "c"), ("b", "d"),
         ("e", "b"), ("e", "c"), ("e", "d"), ("f", "c")),
    )
    design = find_minimum_atomic_verifying_set(
        graph, target_edges=[("e", "d")], costs={"b": 2, "d": 3, "e": 4, "f": 5},
    )
    assert design.targets == ("a",)
    assert design.total_cost == 1
    assert find_minimum_atomic_verifying_set(
        graph, target_edges=[("e", "c")],
    ).targets == ()


@pytest.mark.parametrize("prior", [(), (("A", "C"),)])
def test_atomic_verification_matches_literal_cut_signature_partitions(prior):
    nodes = ("C", "A", "D", "B")
    arcs = (("A", "B"), ("A", "C"), ("B", "C"), ("B", "D"), ("C", "D"))
    graph = _dag(nodes, arcs)
    costs = {"A": Fraction(1, 2), "B": 0, "C": 3, "D": Fraction(2, 3)}
    for target_edges in (None, (("A", "C"), ("C", "D")), (("B", "D"),), ()):
        plan = find_minimum_atomic_verifying_set(
            graph, target_edges=target_edges, costs=costs, prior_targets=prior,
        )
        directed = set(arcs if target_edges is None else target_edges)
        assert plan.total_cost == _minimum_verification(nodes, arcs, directed, costs, prior)
        assert all(
            directed <= candidate
            for candidate in _compatible_dags(nodes, arcs, (*prior, *((v,) for v in plan.targets)))
        )


def test_atomic_and_subset_verification_on_four_vertex_dags():
    # Includes colliders, disconnected targets, and partially oriented classes.
    nodes = tuple("DABC")
    possible = tuple(combinations("ABCD", 2))
    costs = {"A": Fraction(1, 2), "C": 2}
    prior = (("A", "D"),)
    for mask in range(1 << len(possible)):
        arrows = tuple(edge for i, edge in enumerate(possible) if mask & (1 << i))
        graph = _dag(nodes, arrows)
        for requested in (None, arrows[::2]):
            design = find_minimum_atomic_verifying_set(
                graph, costs=costs, target_edges=requested, prior_targets=prior,
            )
            required = set(arrows if requested is None else requested)
            assert design.total_cost == _minimum_verification(
                nodes, arrows, required, costs, prior,
            )
            assert all(
                required <= candidate for candidate in _compatible_dags(
                    nodes, arrows, (*prior, *((v,) for v in design.targets)),
                )
            )


def test_covered_edges_follow_the_declared_vertex_order():
    arrows = (("A", "B"), ("C", "D"))
    assert covered_edges(_dag(tuple("ABCD"), arrows)) == arrows
    assert covered_edges(_dag(tuple("CDAB"), arrows)) == arrows[::-1]


def test_off_target_xor_and_exact_marginals_keep_joint_outcomes():
    # Choo–Shiragur–Uhler (AISTATS 2024), Lemma 10: disjoint covered edges.
    graph = _dag(tuple("ABCD"), (("A", "B"), ("C", "D")))
    coverage = off_target_verification_coverage(graph, {
        "action": [((), Fraction(1, 4)), (("A", "B", "C"), Fraction(1, 4)),
                   (("A", "C"), Fraction(1, 2))],
    })
    assert coverage.required_edges == (("A", "B"), ("C", "D"))
    action, = coverage.actions
    assert action.name == "action"
    assert action.edge_probabilities == (Fraction(1, 2), Fraction(3, 4))
    assert {(row.targets, row.cut_edges) for row in action.outcomes} == {
        ((), ()), (("A", "B", "C"), (("C", "D"),)),
        (("A", "C"), (("A", "B"), ("C", "D"))),
    }


def test_off_target_exact_policy_uses_joint_distribution_and_retries():
    graph = _dag(tuple("ABCD"), (("A", "B"), ("C", "D")))
    coupled = {"attempt": [((), Fraction(1, 2)), (("A", "C"), Fraction(1, 2))]}
    exclusive = {"attempt": [("A", Fraction(1, 2)), ("C", Fraction(1, 2))]}
    coupled_policy = find_optimal_off_target_verifying_policy(graph, coupled)
    exclusive_policy = find_optimal_off_target_verifying_policy(graph, exclusive)
    assert coupled_policy is not None and exclusive_policy is not None
    # A single success takes two tries. Seeing both categories takes three.
    assert coupled_policy.expected_cost == 2
    assert exclusive_policy.expected_cost == 3
    assert exclusive_policy.actions[frozenset({("A", "B")})] == "attempt"


def test_off_target_policy_chooses_from_observed_remaining_edges():
    graph = _dag(tuple("ABCD"), (("A", "B"), ("C", "D")))
    actions = {"both": [("A", Fraction(1, 2)), ("C", Fraction(1, 2))],
               "first": [("A", 1)], "second": [("C", 1)]}
    policy = find_optimal_off_target_verifying_policy(
        graph, actions, costs={"both": Fraction(1, 2)},
    )
    assert policy is not None
    assert policy.expected_cost == Fraction(3, 2)
    assert policy.actions[frozenset({("A", "B"), ("C", "D")})] == "both"
    assert policy.actions[frozenset({("C", "D")})] == "both"


def test_verification_validates_domain_and_reports_infeasible_policy():
    graph = _dag(tuple("AB"), (("A", "B"),))
    with pytest.raises(GraphValidationError, match="target edge"):
        find_minimum_atomic_verifying_set(graph, target_edges=[("B", "A")])
    with pytest.raises(GraphValidationError):
        find_minimum_atomic_verifying_set(graph, prior_targets="A")
    with pytest.raises(GraphValidationError):
        off_target_verification_coverage(graph, {"attempt": [("A", Fraction(1, 3))]})
    assert find_optimal_off_target_verifying_policy(graph, {"attempt": [(("A", "B"), 1)]}) is None
    complete = find_optimal_off_target_verifying_policy(
        graph, {}, prior_targets=[("A",)],
    )
    assert complete is not None and complete.expected_cost == 0 and not complete.actions
    with pytest.raises(SearchBudgetExceeded):
        find_optimal_off_target_verifying_policy(graph, {"attempt": [("A", 1)]}, max_states=1)
