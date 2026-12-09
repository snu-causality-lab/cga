from itertools import combinations, product

import pytest

from causal_graph_algorithms import (
    BackgroundKnowledge,
    CPDAG,
    EndpointMarkedGraph,
    Mark,
    MPDAG,
    NoConsistentExtension,
    PDAG,
    PDAGDomainError,
    meek_closure,
    tiered_mpdag,
)


def test_bang_didelez_figures_1_and_2():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text(
        "A --- B; A --- C; C --- D; C --- F; F --- G; B --> E; D --> E"
    ))

    result = tiered_mpdag(graph, (("A", "B"), ("C", "D", "E"), ("F", "G")))
    assert isinstance(result, MPDAG)
    assert result.topology.edge("A", "B") == (Mark.TAIL, Mark.TAIL)
    for source, target in (("A", "C"), ("C", "F"), ("B", "E"), ("D", "E"),
                           ("C", "D"), ("F", "G")):
        assert result.topology.edge(source, target) == (Mark.TAIL, Mark.ARROW)
    assert len(result.topology.edges) == 7

    # The paper's definition forbids every later-to-earlier arrow, including
    # nonadjacencies. An explicit encoding must give the same restriction.
    forbidden = (
        (later, earlier)
        for later in ("C", "D", "E", "F", "G")
        for earlier in ("A", "B")
    )
    other_forbidden = ((later, earlier) for later in ("F", "G") for earlier in ("C", "D", "E"))
    explicit = BackgroundKnowledge(forbidden=(*forbidden, *other_forbidden))
    assert result == meek_closure(graph, knowledge=explicit)


def test_figure_2_marks_match_the_literal_restricted_dag_class():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text(
        "A --- B; A --- C; C --- D; C --- F; F --- G; B --> E; D --> E"
    ))
    tiers = (("A", "B"), ("C", "D", "E"), ("F", "G"))
    rank = {v: i for i, group in enumerate(tiers) for v in group}
    lines = (("A", "B"), ("A", "C"), ("C", "D"), ("C", "F"), ("F", "G"))
    arrows = {("B", "E"), ("D", "E")}
    skeleton = {frozenset(pair) for pair in (*lines, *arrows)}
    fixed_collider = {(frozenset(("B", "D")), "E")}
    completions = []
    for signs in product((False, True), repeat=len(lines)):
        # The remaining skeleton after removing the sink E is a tree.
        directed = arrows | {
            (b, a) if reversed_edge else (a, b)
            for (a, b), reversed_edge in zip(lines, signs)
        }
        if any(rank[a] > rank[b] for a, b in directed):
            continue
        colliders = {
            (frozenset((a, b)), node)
            for node in rank
            for a, b in combinations((a for a, b in directed if b == node), 2)
            if frozenset((a, b)) not in skeleton
        }
        if colliders == fixed_collider:
            completions.append(directed)

    assert len(completions) == 2
    result = tiered_mpdag(graph, tiers)
    assert isinstance(result, MPDAG)
    assert set.intersection(*completions) == {
        (a, b) for a in rank for b in rank if result.topology.edge(a, b) == (Mark.TAIL, Mark.ARROW)
    }


def test_single_tier_preserves_the_cpdag_marks():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; B --- C"))
    result = tiered_mpdag(graph, ({"A", "B", "C"},))
    assert isinstance(result, MPDAG)
    assert result.topology == graph.topology


def test_two_tiers_cannot_reverse_a_compelled_edge():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --> B; C --> B"))
    result = tiered_mpdag(graph, (("B",), ("A", "C")))
    assert isinstance(result, NoConsistentExtension)
    assert result.reason == "background_inconsistent"


def test_two_tiers_cannot_force_an_unshielded_collider():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; C --- B"))
    result = tiered_mpdag(graph, (("A", "C"), ("B",)))
    assert isinstance(result, NoConsistentExtension)
    assert result.reason == "background_inconsistent"


@pytest.mark.parametrize("tiers", [
    (("A",),),
    (("A", "A", "B"),),
    (("A",), ("A", "B")),
    (("A", "B", "unknown"),),
    (("A",), (), ("B",)),
    ("A", "B"),
    {("A",), ("B",)},
    (("A",), (1,)),
])
def test_tiers_must_partition_the_vertices(tiers):
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B"))
    with pytest.raises(PDAGDomainError):
        tiered_mpdag(graph, tiers)


def test_tiered_mpdag_requires_a_cpdag():
    with pytest.raises(PDAGDomainError, match="CPDAG"):
        tiered_mpdag(PDAG(EndpointMarkedGraph.from_text("A --- B")), (("A", "B"),))
