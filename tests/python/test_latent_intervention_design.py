from fractions import Fraction
from itertools import permutations

import pytest

from causal_graph_algorithms import DAG, DirectedBidirectedGraph, GraphValidationError, SearchBudgetExceeded
from causal_graph_algorithms.latent_intervention_design import (
    find_strongly_separating_design,
    p_colliders,
    plan_adjacent_latent_tests,
)


def test_adjacent_latent_batches_use_induced_matchings_and_parent_interventions():
    arrows = (("a", "b"), ("c", "d"), ("p", "a"), ("q", "d"))
    graph = DAG.from_graph(DirectedBidirectedGraph(
        nodes=("a", "b", "c", "d", "p", "q"),
        directed=arrows,
    ))
    batches = plan_adjacent_latent_tests(graph)
    assert {edge for batch in batches for edge in batch.edges} == set(arrows)
    assert sum(len(batch.edges) for batch in batches) == len(arrows)
    skeleton = {frozenset(edge) for edge in arrows}
    for batch in batches:
        endpoints = {node for edge in batch.edges for node in edge}
        assert len(endpoints) == 2 * len(batch.edges)
        assert {edge for edge in skeleton if edge <= endpoints} == set(map(frozenset, batch.edges))
        assert set(batch.see_targets) == {u for u, v in arrows if v in endpoints and u not in endpoints}
        assert set(batch.do_targets) == set(batch.see_targets) | {u for u, _ in batch.edges}
    combined = next(batch for batch in batches if set(batch.edges) == {("a", "b"), ("c", "d")})
    assert combined.see_targets == ("p", "q")
    assert combined.do_targets == ("a", "c", "p", "q")


def test_adjacent_latent_batch_excludes_edges_joined_by_another_edge():
    graph = DAG.from_text("a -> b; b -> c; c -> d; z")
    assert len(plan_adjacent_latent_tests(graph)) == 3
    assert plan_adjacent_latent_tests(DAG.from_text("a; b")) == ()


def test_cost_aware_strong_separation_uses_singleton_codes_for_expensive_nodes():
    nodes = tuple("abcdefghijkl")
    costs = {"a": Fraction(99, 2), "b": 100}
    result = find_strongly_separating_design(nodes, max_experiments=11, costs=costs)
    assert result is not None
    assert len(result.targets) <= 11
    assert sum("a" in target for target in result.targets) == 1
    assert sum("b" in target for target in result.targets) == 1
    assert all(any(u in target and v not in target for target in result.targets)
               for u, v in permutations(nodes, 2))
    assert result.total_cost == sum(costs.get(v, 1) for target in result.targets for v in target)
    assert result.total_cost < 2 * sum(costs.get(v, 1) for v in nodes)


def test_strong_separation_feasibility_and_tight_budget():
    nodes = tuple("abcde")
    impossible = find_strongly_separating_design(nodes, max_experiments=3)
    assert impossible is None
    result = find_strongly_separating_design(nodes, max_experiments=4, costs={"a": 5})
    assert result is not None
    assert all(any(u in target and v not in target for target in result.targets)
               for u, v in permutations(nodes, 2))
    assert all(sum(v in target for target in result.targets) == 2 for v in nodes)
    assert result.total_cost == 18
    singleton = find_strongly_separating_design(nodes, max_experiments=5)
    assert singleton is not None and singleton.total_cost == 5


def test_addanki_figure_1_p_collider_with_explicit_latent_root_paths():
    # Resolve Figure 1's dotted paths via two exogenous latent roots.
    observed = ("i", "a", "k", "b", "p", "j")
    graph = DAG.from_text("i <- L1 -> a -> k <- b <- L2 -> j; k -> p -> j")
    assert p_colliders(graph, "i", "j", observed=observed) == ("k",)
    assert p_colliders(graph, "j", "i", observed=observed) == ("k",)
    cut = DAG.from_text("i <- L1 -> a -> k <- b <- L2 -> j; p -> j")
    assert p_colliders(cut, "i", "j", observed=observed) == ()


def test_p_collider_needs_a_single_simple_path_containing_both_arrows():
    graph = DAG.from_text("i -> a -> k <- b <- a; k -> p -> j")
    # k is an ancestor of p, but visiting both its parents on a path from
    # i to j would require revisiting a or k.
    assert p_colliders(graph, "i", "j", observed=graph.topology.nodes) == ()


def test_p_collider_matches_literal_paths_on_small_dags():
    for graph in (
        DAG.from_text("i -> a <- L -> j; a -> p -> j"),
        DAG.from_text("i -> a -> j; i -> b -> j; a -> b"),
    ):
        raw = graph.topology
        observed = set(raw.nodes) - {"L"}
        edges = set(raw.directed)
        pairs = tuple(permutations(observed, 2))
        ancestors = set(edges)
        for c in raw.nodes:
            ancestors.update((a, b) for a, b in pairs
                             if (a, c) in ancestors and (c, b) in ancestors)
        for left, right in (("i", "j"), ("i", "a")):
            parents = {u for u, v in edges if u in observed and v in {left, right}}
            inner = tuple(v for v in raw.nodes if v not in {left, right})
            colliders = set()
            for length in range(1, len(inner) + 1):
                for middle in permutations(inner, length):
                    path = (left, *middle, right)
                    if not all((u, v) in edges or (v, u) in edges for u, v in zip(path, path[1:])):
                        continue
                    for u, v, w in zip(path, path[1:], path[2:]):
                        if (u, v) in edges and (w, v) in edges and v in observed:
                            if v in parents or any((v, p) in ancestors for p in parents):
                                colliders.add(v)
            assert set(p_colliders(graph, left, right, observed=observed)) == colliders


def test_latent_design_validation_and_path_search_budget():
    nonroot = DAG.from_text("i -> l -> c; l -> j")
    with pytest.raises(GraphValidationError, match="exogenous"):
        p_colliders(nonroot, "i", "j", observed=("i", "c", "j"))
    graph = DAG.from_text("i -> k <- b -> j; k -> p -> j")
    with pytest.raises(SearchBudgetExceeded, match="max_states"):
        p_colliders(graph, "i", "j", observed=graph.topology.nodes, max_states=1)
    with pytest.raises(GraphValidationError, match="nonnegative"):
        find_strongly_separating_design(("a", "b"), max_experiments=2, costs={"a": -1})
