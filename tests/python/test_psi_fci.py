import pytest

from causal_graph_algorithms import (
    CIDomainError,
    DAG,
    EndpointMarkedGraph,
    Mark,
    SearchBudgetExceeded,
    d_separated,
    d_separated_sets,
    learn_psi_fci,
    psi_soft_intervention_mag,
)


def test_jaber_figure_2_all_three_phases():
    # NeurIPS 2020, Figure 1(a) and Example 6. Write the latent DAG and
    # its single added arrow directly, without using the library's Ψ-MAG.
    base = DAG.from_text("Z --> X --> Y; Z --> Y; X --> W; Y --> W; X <-- L --> W")
    augmented = DAG.from_text(
        "Z --> X --> Y; Z --> Y; X --> W; Y --> W; X <-- L --> W; __F0 --> X"
    )

    def ci(statement):
        return d_separated_sets(base, statement.left, statement.right, statement.given)

    def invariant(i, j, y, given):
        assert (i, j) == (0, 1)
        return d_separated(augmented, "__F0", y, given)

    result = learn_psi_fci(("X", "Y", "Z", "W"), ci, invariant, regime_count=2)

    def expected(edges):
        graph = EndpointMarkedGraph.from_text(edges)
        return EndpointMarkedGraph(nodes=result.graph.nodes, edges=graph.edges)

    assert result.comparison_nodes == {"__F0": (0, 1)}
    assert result.separating_sets[frozenset(("__F0", "Y"))] == ("X", "Z")
    assert result.skeleton == expected(
        "__F0 o-o X; __F0 o-o W; Z o-o X; Z o-o Y; Z o-o W; X o-o Y; X o-o W; Y o-o W"
    )
    assert result.collider_graph == expected(
        "__F0 o-> X; __F0 o-> W; Z o-> X; Z o-o Y; Z o-> W; X o-o Y; X o-o W; Y o-> W"
    )
    assert result.graph == expected(
        "__F0 --> X; __F0 --> W; Z o-> X; Z --> Y; Z o-> W; X --> Y; X o-> W; Y o-> W"
    )

    # Example 7: Figure 1(d/e) are two realizations which disagree on
    # every circle endpoint in Figure 2(c).
    alternate = DAG.from_text(
        "X --> Y; Z --> Y; X <-- Lxz --> Z; Z <-- Lzw --> W; "
        "X <-- Lxw --> W; W <-- Lwy --> Y"
    )
    observed = ("X", "Y", "Z", "W")
    left_mag = psi_soft_intervention_mag(base, observed=observed, regimes=({}, {"X": 1}))
    right_mag = psi_soft_intervention_mag(
        alternate, observed=observed, regimes=({}, {"X": 1, "W": 1}),
    )
    for left, am, right, bm in result.graph.edges:
        left_marks = left_mag.topology.edge(left, right)
        right_marks = right_mag.topology.edge(left, right)
        assert left_marks is not None and right_marks is not None
        common = tuple(
            a if a == b else Mark.CIRCLE for a, b in zip(left_marks, right_marks, strict=True)
        )
        assert common == (am, bm)


def test_three_regimes_and_collision_preserve_ordered_comparison_vertices():
    # Three different mechanisms at X and one independent observed variable.
    # Each pair has its own comparison root with X as its sole child.
    base = DAG.from_text("X --> Y; __F0")
    augmented = DAG.from_text("X --> Y; __F0; __F1 --> X; __F2 --> X; __F3 --> X")
    root_by_pair = {(0, 1): "__F1", (0, 2): "__F2", (1, 2): "__F3"}
    roots = ("__F1", "__F2", "__F3")
    observed = {"X", "Y", "__F0"}

    def ci(statement):
        assert statement.left | statement.right | statement.given <= observed
        return d_separated_sets(base, statement.left, statement.right, statement.given)

    def invariant(i, j, y, given):
        assert set(given) <= observed - {y}
        root = root_by_pair[i, j]
        return d_separated(augmented, root, y, (*given, *(f for f in roots if f != root)))

    result = learn_psi_fci(("X", "Y", "__F0"), ci, invariant, regime_count=3)
    assert tuple(result.comparison_nodes.items()) == tuple(
        (root, pair) for pair, root in root_by_pair.items()
    )
    assert result.separating_sets[frozenset(("X", "__F0"))] == roots
    assert result.separating_sets[frozenset(("__F1", "Y"))] == ("X", "__F2", "__F3")
    assert result.separating_sets[frozenset(("__F1", "__F2"))] == ()
    directed = {(a, b) for a in result.graph.nodes for b in result.graph.directed_children(a)}
    assert directed == {("X", "Y")} | {(root, "X") for root in roots}
    assert result.oracle_queries == 25


def test_psi_fci_oracle_answers_and_global_budget_are_enforced():
    with pytest.raises(CIDomainError, match="return bool"):
        learn_psi_fci(("X", "Y"), lambda s: 1, lambda *args: False, regime_count=2)
    with pytest.raises(CIDomainError, match="return bool"):
        learn_psi_fci(("X",), lambda s: False, lambda *args: 1, regime_count=2)
    with pytest.raises(CIDomainError, match="regime_count"):
        learn_psi_fci(("X",), lambda s: False, lambda *args: False, regime_count=0)
    with pytest.raises(SearchBudgetExceeded, match="max_queries"):
        learn_psi_fci(("X", "Y"), lambda s: False, lambda *args: False, regime_count=2, max_queries=1)
    with pytest.raises(SearchBudgetExceeded, match="max_pairs"):
        learn_psi_fci(("X",), lambda s: False, lambda *args: False, regime_count=10, max_pairs=100)


def test_psi_fci_keeps_comparison_root_in_observed_sepset_for_r0():
    # Independent X and Y whose mechanisms both differ across the regimes.
    # The paper adds the comparison root to SepSet(X, Y) to keep the fork.
    result = learn_psi_fci(
        ("X", "Y"), lambda s: True, lambda *args: False, regime_count=2,
    )
    assert result.separating_sets[frozenset(("X", "Y"))] == ("__F0",)
    assert result.collider_graph == result.skeleton
    assert result.graph.directed_children("__F0") == {"X", "Y"}
