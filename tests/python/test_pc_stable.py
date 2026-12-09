from itertools import combinations

import pytest

from causal_graph_algorithms import (
    CIDomainError,
    CIStatement,
    DAG,
    DirectedBidirectedGraph,
    Mark,
    SeparationCIOracle,
    pc_stable_skeleton,
)


_NODES = ("X1", "X2", "X3", "X4", "X5")
_ORDER_1 = ("X1", "X4", "X2", "X3", "X5")
_ORDER_2 = ("X1", "X3", "X4", "X2", "X5")
_ORDER_4 = ("X1", "X4", "X3", "X2", "X5")


def _figure_2_oracle():
    graph = DAG.from_graph(DirectedBidirectedGraph(
        nodes=_NODES,
        directed=(
            ("X1", "X3"), ("X1", "X4"), ("X1", "X5"), ("X2", "X3"),
            ("X2", "X5"), ("X3", "X4"), ("X3", "X5"), ("X4", "X5"),
        ),
    ))
    exact = SeparationCIOracle(graph)
    erroneous = CIStatement("X3", "X4", ("X1", "X5"))
    return lambda statement: exact(statement) or statement == erroneous


def _edges(result):
    assert all(a_mark is b_mark is Mark.TAIL for _, a_mark, _, b_mark in result.skeleton.edges)
    return {frozenset((a, b)) for a, _, b, _ in result.skeleton.edges}


def test_example_4_freezes_adjacencies_at_the_start_of_the_order():
    # Figure 2(b) removes all three pairs even when X3--X4 is removed
    # before X4's old adjacency is used to separate X2 from X4.
    removed = {
        frozenset(("X1", "X2")): frozenset(),
        frozenset(("X2", "X4")): frozenset(("X1", "X3")),
        frozenset(("X3", "X4")): frozenset(("X1", "X5")),
    }
    expected = set(map(frozenset, combinations(_NODES, 2))) - removed.keys()
    for order in (_ORDER_1, _ORDER_2):
        found = pc_stable_skeleton(order, _figure_2_oracle())
        assert found.skeleton.nodes == order
        assert _edges(found) == expected
        assert {pair: frozenset(given) for pair, given in found.separating_sets.items()} == removed


def test_example_2_exact_oracle_preserves_skeleton_but_changes_separating_set():
    # Figure 3(a) offers either X2 or X3 as a separator of X1 and X4.
    arrows = (("X1", "X2"), ("X2", "X3"), ("X3", "X4"), ("X1", "X5"), ("X4", "X5"))
    oracle = SeparationCIOracle(DAG.from_graph(DirectedBidirectedGraph(nodes=_NODES, directed=arrows)))
    left = pc_stable_skeleton(_ORDER_1, oracle)
    right = pc_stable_skeleton(_ORDER_4, oracle)
    assert _edges(left) == _edges(right) == set(map(frozenset, arrows))
    pair = frozenset(("X1", "X4"))
    assert left.separating_sets[pair] == ("X2",)
    assert right.separating_sets[pair] == ("X3",)


def test_conditioning_limit_keeps_edges_with_only_larger_separators():
    calls = []
    sample = _figure_2_oracle()

    def oracle(statement):
        calls.append(statement)
        return sample(statement)

    found = pc_stable_skeleton(_ORDER_2, oracle, max_conditioning_size=1)
    assert max(len(query.given) for query in calls) == 1
    assert dict(found.separating_sets) == {frozenset(("X1", "X2")): ()}


def test_single_vertex_needs_no_conditioning_queries():
    def unexpected(statement):
        raise AssertionError(f"unexpected CI query: {statement}")

    found = pc_stable_skeleton(("isolated",), unexpected)
    assert found.skeleton.nodes == ("isolated",)
    assert _edges(found) == set()
    assert not found.separating_sets


@pytest.mark.parametrize("limit", [True, -1, 1.5])
def test_conditioning_limit_requires_a_nonnegative_integer(limit):
    with pytest.raises(CIDomainError, match="nonnegative integer"):
        pc_stable_skeleton(_NODES, lambda _: False, max_conditioning_size=limit)


def test_rejects_scores_and_duplicate_labels():
    with pytest.raises(CIDomainError, match="bool"):
        pc_stable_skeleton(("A", "B"), lambda _: 1)
    with pytest.raises(CIDomainError, match="duplicate"):
        pc_stable_skeleton(("A", "A"), lambda _: False)
