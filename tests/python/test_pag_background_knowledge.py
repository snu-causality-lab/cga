from __future__ import annotations

from collections import Counter
from itertools import product
from math import fsum, log

import pytest

from causal_graph_algorithms import (
    ClosedPAG,
    EndpointMarkedGraph,
    Mark,
    MaximalAncestralGraph,
    orient_mag_background_knowledge,
    rank_mag_local_interventions,
)
from causal_graph_algorithms.errors import MAGListingResourceLimitError, PAGDomainError
from causal_graph_algorithms.separator_search import SearchBudgetExceeded

from .oracles import (
    MixedEdgeAtom,
    endpoint_graph_is_ancestral_by_definition,
    m_separation_signature_by_all_conditioning_subsets,
    nonmaximal_pair_by_all_conditioning_sets,
)

T, H, O = Mark.TAIL, Mark.ARROW, Mark.CIRCLE
Edge = tuple[str, Mark, str, Mark]


def _mag(nodes: tuple[str, ...], edges: tuple[Edge, ...]) -> MaximalAncestralGraph:
    return MaximalAncestralGraph.from_graph(EndpointMarkedGraph(nodes=nodes, edges=edges))


def _atoms(topology: EndpointMarkedGraph) -> tuple[MixedEdgeAtom, ...]:
    return tuple((a, at_a is H, b, at_b is H) for a, at_a, b, at_b in topology.edges)


def _literal_members(
    pag: ClosedPAG,
    representative: MaximalAncestralGraph,
    knowledge: dict[tuple[str, str], Mark],
) -> tuple[tuple[MixedEdgeAtom, ...], ...]:
    """Evaluate each completion by ancestrality, all-Z CI, and maximality."""
    nodes, edges = pag.topology.nodes, pag.topology.edges
    signature = m_separation_signature_by_all_conditioning_subsets(
        nodes, _atoms(representative.topology)
    )
    choices: list[tuple[bool, ...]] = []
    for a, at_a, b, at_b in edges:
        for source, target, mark in ((a, b, at_a), (b, a, at_b)):
            fixed = knowledge.get((source, target), mark)
            choices.append((False, True) if fixed is O else (fixed is H,))

    compatible = []
    for bits in product(*choices):
        candidate = tuple(
            (a, bits[2 * i], b, bits[2 * i + 1]) for i, (a, _, b, _) in enumerate(edges)
        )
        if (
            endpoint_graph_is_ancestral_by_definition(nodes, candidate)
            and nonmaximal_pair_by_all_conditioning_sets(nodes, candidate) is None
            and m_separation_signature_by_all_conditioning_subsets(nodes, candidate) == signature
        ):
            compatible.append(candidate)
    return tuple(compatible)


# Figure 8 in the ICML 2025 camera-ready PDF, paired with one compatible MAG each.
P1 = _mag(
    ("A", "B", "C", "D"),
    (("D", T, "B", H), ("D", T, "C", H), ("B", T, "C", H), ("B", T, "A", H), ("C", T, "A", H)),
)
P2 = _mag(
    ("A", "B", "D", "T1", "T2"),
    (
        ("D", T, "T1", H), ("D", T, "T2", H), ("D", H, "B", H), ("A", H, "B", H),
        ("T1", H, "B", H), ("T2", H, "B", H), ("T1", T, "A", H), ("T2", T, "A", H),
    ),
)


@pytest.mark.parametrize(
    "representative,knowledge,edge,expected,count,rule",
    [
        (P1, {("D", "B"): T}, ("C", "A"), (T, O), 10, 17),
        (P2, {("D", "B"): H}, ("A", "B"), (H, H), 9, 18),
    ],
)
def test_figure8_extra_marks_agree_with_independent_mags(
    representative: MaximalAncestralGraph,
    knowledge: dict[tuple[str, str], Mark],
    edge: tuple[str, str],
    expected: tuple[Mark, Mark],
    count: int,
    rule: int,
) -> None:
    """Proposition 2 and Figure 8, https://proceedings.mlr.press/v267/wang25y.html."""
    pag = ClosedPAG.from_mag(representative)
    oracle = _literal_members(pag, representative, knowledge)
    result = orient_mag_background_knowledge(pag, endpoint_marks=knowledge, max_members=100)
    assert result.pag is pag
    assert result.compatible_count == len(oracle) == count
    assert result.topology.edge(*edge) == expected
    assert rule in result.applied_rules
    for member in oracle:
        for a, at_a, b, at_b in result.topology.edges:
            bit_a, bit_b = next((left_bit, right_bit) for left, left_bit, right, right_bit in member
                                if (left, right) == (a, b))
            if at_a is not O:
                assert bit_a is (at_a is H)
            if at_b is not O:
                assert bit_b is (at_b is H)


def test_r17_requires_tail_at_outside_end() -> None:
    from causal_graph_algorithms.mag_background_knowledge import _r17
    from causal_graph_algorithms.pag import _PAGState

    firing = (("D", T, "C", O), ("C", O, "A", O), ("A", O, "D", O),
              ("C", T, "B", O), ("A", O, "B", O))
    near_miss = (("D", O, "C", T), *firing[1:])
    for edges, forces in ((firing, True), (near_miss, False)):
        topology = EndpointMarkedGraph(nodes=("A", "B", "C", "D"), edges=edges)
        assert (("A", "B", T) in _r17(_PAGState.from_topology(topology, separators={}))) is forces


def test_r18_rejects_a_chord_and_checks_circle_on_unbridged_body() -> None:
    from causal_graph_algorithms.mag_background_knowledge import _r18
    from causal_graph_algorithms.pag import _PAGState

    nodes = ("A", "B", "D", "T1", "T2", "F1", "F2")
    base = (("A", O, "B", H), ("B", H, "D", H), ("D", O, "T1", O), ("D", O, "T2", O),
            ("T1", T, "A", H), ("T2", T, "A", H))

    def fires(edges: tuple[Edge, ...]) -> bool:
        topology = EndpointMarkedGraph(nodes=nodes, edges=edges)
        return ("A", "B", H) in _r18(_PAGState.from_topology(topology, separators={}))

    assert fires(base)
    assert not fires((*base, ("D", O, "A", O)))
    bridged_starts = (
        *base, ("T1", H, "T2", H), ("F1", O, "T1", H), ("F2", O, "T2", H),
        ("F1", O, "F2", O), ("D", O, "F2", O),
    )
    assert fires((*bridged_starts, ("D", O, "F1", O)))
    assert not fires((*bridged_starts, ("D", T, "F1", O)))


def test_r18_unbridged_body_must_have_an_edge() -> None:
    from causal_graph_algorithms.mag_background_knowledge import _r18
    from causal_graph_algorithms.pag import _PAGState

    # Wang–Tao–Zhou (2024), Definition 1 requires at least one circle–circle
    # edge. A singleton between bidirected anchors permits this MAG with A → B.
    representative = _mag(
        ("A", "B", "D", "T1", "T2", "F"),
        (
            ("A", T, "B", H), ("D", H, "B", H), ("T1", H, "T2", H),
            ("T1", T, "A", H), ("T1", T, "D", H), ("T1", T, "B", H),
            ("T2", T, "A", H), ("T2", T, "D", H), ("T2", T, "B", H),
            ("F", H, "T1", H), ("F", H, "T2", H), ("F", T, "D", H), ("F", T, "B", H),
        ),
    )
    pag = ClosedPAG.from_mag(representative)
    state = _PAGState.from_topology(pag.topology, separators={})
    state.marks.update({
        ("D", "B"): H, ("T1", "T2"): H, ("T2", "T1"): H,
        ("T1", "F"): H, ("T2", "F"): H, ("T1", "A"): T, ("T2", "A"): T,
    })
    assert state.topology().edge("A", "B") == (O, H)
    assert state.topology().edge("D", "F") == (O, O)
    assert state.topology().edge("F", "T1") == (O, H)
    assert state.topology().edge("F", "T2") == (O, H)
    assert representative.topology.edge("A", "B") == (T, H)
    assert ("A", "B", H) not in _r18(state)


def test_rank_by_shannon_entropy_of_marks_at_the_target() -> None:
    # The Wang–Du–Zhou §6 criterion groups by the marks at the chosen vertex.
    seed = _mag(("A", "B", "C", "Isolated"), (("A", T, "B", H), ("B", T, "C", H)))
    pag = ClosedPAG.from_mag(seed)
    oracle = _literal_members(pag, seed, {})
    scores = rank_mag_local_interventions(pag, max_members=20)
    assert scores[0].vertex == "B"
    assert scores[-1].vertex == "Isolated" and scores[-1].entropy == 0.0
    assert tuple(score.vertex for score in scores if score.vertex in ("A", "C")) == ("A", "C")
    for score in scores:
        counts = Counter(tuple(
            left_arrow if left == score.vertex else right_arrow
            for left, left_arrow, right, right_arrow in graph
            if score.vertex in (left, right)
        ) for graph in oracle)
        assert score.outcome_counts == tuple(sorted(counts.values(), reverse=True))
        assert score.entropy == pytest.approx(
            -fsum((count / len(oracle)) * log(count / len(oracle)) for count in counts.values())
        )


def test_invalid_knowledge_and_budgets_fail_closed() -> None:
    pag = ClosedPAG.from_mag(P2)
    with pytest.raises(PAGDomainError, match="inconsistent"):
        orient_mag_background_knowledge(
            pag, endpoint_marks={("D", "B"): H, ("A", "B"): T}, max_members=100
        )
    with pytest.raises(PAGDomainError, match="adjacency"):
        orient_mag_background_knowledge(pag, endpoint_marks={("T1", "T2"): H}, max_members=100)
    with pytest.raises(PAGDomainError, match="tail or arrowhead"):
        orient_mag_background_knowledge(pag, endpoint_marks={("D", "B"): O}, max_members=100)
    with pytest.raises(SearchBudgetExceeded, match="max_nodes"):
        rank_mag_local_interventions(pag, max_members=100, max_nodes=4)
    with pytest.raises(SearchBudgetExceeded, match="max_circle_endpoints"):
        rank_mag_local_interventions(pag, max_members=100, max_circle_endpoints=0)
    with pytest.raises(MAGListingResourceLimitError, match="max_members"):
        rank_mag_local_interventions(pag, max_members=1)
    with pytest.raises(MAGListingResourceLimitError, match="max_members"):
        orient_mag_background_knowledge(
            ClosedPAG.from_mag(P1), endpoint_marks={("D", "B"): T}, max_members=10
        )
    restricted = rank_mag_local_interventions(
        pag, endpoint_marks={("D", "B"): H}, max_members=100
    )
    assert all(sum(score.outcome_counts) == 9 for score in restricted)
