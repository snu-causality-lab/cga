"""Graphical contrasts from Zhang (2008), Figures 3–5 and 9–10."""

from itertools import chain, combinations, permutations

import pytest

from causal_graph_algorithms import (
    CausalPAG,
    EndpointMarkedGraph,
    Mark,
    MaximalAncestralGraph,
    PAGDomainError,
    SearchBudgetExceeded,
    check_pag_do_calculus_rule,
    check_pag_intervention_invariance,
    manipulate_pag,
)

from .oracles import (
    MixedEdgeAtom,
    directed_edge_visibility_witness_by_simple_paths,
    no_selection_census,
    strict_ancestors_by_simple_paths,
)


def _pag(text: str) -> CausalPAG:
    return CausalPAG.from_mag(MaximalAncestralGraph.from_text(text))


def _figure_four() -> CausalPAG:
    # The representative MAG in Figure 3(a) yields this PAG.
    return _pag("PSH -> S; I -> S; G -> S; G -> L; S -> L")


def test_figure_five_invariance_and_rule_two_differ() -> None:
    # Fig. 5, p. 1447, has every edge except X–W. Its PAG has only circles.
    pag = _pag("X <-> Y; X -> Z; Y -> Z; Y -> W; Z -> W")
    assert all(a is b is Mark.CIRCLE for _, a, _, b in pag.topology.edges)
    args = dict(outcomes="W", interventions="X", conditioned_on=("Y", "Z"))
    assert check_pag_intervention_invariance(pag, **args).entailed
    rule = check_pag_do_calculus_rule(pag, rule=2, **args)
    assert not rule.applicable
    assert rule.possibly_connecting_path == ("X", "Y", "Z", "W")


def test_figure_four_checks_all_three_clauses_and_overlap() -> None:
    pag = _figure_four()
    assert check_pag_intervention_invariance(
        pag, outcomes="L", interventions=("I", "S"), conditioned_on=("G", "S"),
    ).entailed
    overlap = check_pag_intervention_invariance(
        pag, outcomes="L", interventions="G", conditioned_on=("G", "S"),
    )
    assert (overlap.violated_clause, overlap.connecting_path) == (1, ("G", "L"))
    possible_ancestor = check_pag_intervention_invariance(
        pag, outcomes="PSH", interventions="I", conditioned_on="L",
    )
    assert (possible_ancestor.violated_clause, possible_ancestor.connecting_path) == (
        2, ("I", "S", "PSH"),
    )
    outside_ancestors = check_pag_intervention_invariance(
        pag, outcomes="S", interventions="I",
    )
    assert (outside_ancestors.violated_clause, outside_ancestors.connecting_path) == (
        3, ("I", "S"),
    )
    assert check_pag_intervention_invariance(pag, outcomes="I", interventions="S").entailed


def test_surgeries_figures_nine_and_ten_and_lower_priority() -> None:
    pag = _figure_four()
    rule_one = check_pag_do_calculus_rule(
        pag, rule=1, outcomes="I", interventions="L", baseline_interventions="S",
    )
    assert rule_one.applicable
    exchange = check_pag_do_calculus_rule(
        pag, rule=2, outcomes="L", interventions="S", conditioned_on="G",
    )
    assert exchange.applicable
    assert exchange.manipulated_graph.edge("S", "L") is None  # visible outgoing
    assert check_pag_do_calculus_rule(pag, rule=3, outcomes="G", interventions="S").applicable
    failed = check_pag_do_calculus_rule(
        pag, rule=2, outcomes="L", interventions="G", conditioned_on="S",
    )
    assert failed.possibly_connecting_path == ("G", "L")
    assert failed.manipulated_graph.edge("G", "L") == (Mark.ARROW, Mark.ARROW)
    assert manipulate_pag(pag, lower="G", upper="G").edge("G", "L") is None


def test_rule_three_uses_possible_ancestry_after_the_baseline_intervention() -> None:
    pag = _pag("A -> X; B -> X; X -> U; C -> U; U -> Z")
    assert "X" in pag.topology.possible_ancestors_reflexive("Z")
    assert "X" not in manipulate_pag(pag, upper="U").possible_ancestors_reflexive("Z")
    result = check_pag_do_calculus_rule(
        pag, rule=3, outcomes="A", interventions="X", conditioned_on="Z", baseline_interventions="U",
    )
    assert result.applicable
    assert result.manipulated_graph.edge("A", "X") is None


def _mag_clause_holds(
    nodes: tuple[str, ...],
    edges: tuple[MixedEdgeAtom, ...],
    source: str,
    target: str,
    given: frozenset[str],
) -> bool:
    """Evaluate Theorem 24 by literal MAG paths, independent of CGA traversal."""
    marks = {(a, b): (start, end) for a, start, b, end in edges}
    marks.update({(b, a): (end, start) for a, start, b, end in edges})
    directed = frozenset(pair for pair, value in marks.items() if value == (False, True))
    conditioned = given - {source}
    ancestors = conditioned | strict_ancestors_by_simple_paths(nodes, directed, conditioned)
    endpoint_atoms = tuple(
        (a, "arrow" if start else "tail", b, "arrow" if end else "tail")
        for a, start, b, end in edges
    )
    interior = tuple(name for name in nodes if name not in {source, target})
    for length in range(len(interior) + 1):
        for middle in permutations(interior, length):
            path = (source, *middle, target)
            if not all((a, b) in marks for a, b in zip(path[:-1], path[1:], strict=True)):
                continue
            for a, b, c in zip(path, path[1:], path[2:]):
                collider = marks[a, b][1] and marks[b, c][0]
                if (collider and b not in ancestors) or (not collider and b in conditioned):
                    break
            else:
                arrow_into_source = marks[source, path[1]][0]
                if source in given:
                    if arrow_into_source or directed_edge_visibility_witness_by_simple_paths(
                        nodes, endpoint_atoms, source, path[1],
                    ) is None:
                        return False
                elif source in ancestors or not arrow_into_source:
                    return False
    return True


def test_three_vertex_pags_agree_with_literal_mag_class_theorem_24() -> None:
    nodes = ("A", "B", "C")
    for members, _ in no_selection_census(nodes).classes.values():
        representative = EndpointMarkedGraph(
            nodes=nodes,
            edges=(
                (a, Mark.ARROW if start else Mark.TAIL, b, Mark.ARROW if end else Mark.TAIL)
                for a, start, b, end in members[0]
            ),
        )
        pag = CausalPAG.from_mag(MaximalAncestralGraph.from_graph(representative))
        for x, y in permutations(nodes, 2):
            choices = tuple(node for node in nodes if node != y)
            for selected in chain.from_iterable(combinations(choices, n) for n in range(3)):
                expected = all(
                    _mag_clause_holds(nodes, edges, x, y, frozenset(selected)) for edges in members
                )
                result = check_pag_intervention_invariance(pag, outcomes=y, interventions=x, conditioned_on=selected)
                assert result.entailed is expected, (representative, x, y, selected, result)


def test_domain_and_search_budgets() -> None:
    pag = _figure_four()
    with pytest.raises(PAGDomainError, match="causal PAG"):
        check_pag_intervention_invariance(pag.topology, outcomes="L", interventions="S")
    with pytest.raises(PAGDomainError, match="disjoint"):
        check_pag_intervention_invariance(pag, outcomes="L", interventions="L")
    with pytest.raises(PAGDomainError, match="disjoint"):
        check_pag_do_calculus_rule(pag, rule=2, outcomes="L", interventions="S", conditioned_on="S")
    with pytest.raises(PAGDomainError, match="rule"):
        check_pag_do_calculus_rule(pag, rule=True, outcomes="L", interventions="S")
    with pytest.raises(SearchBudgetExceeded, match="max_path_extensions=0"):
        check_pag_intervention_invariance(pag, outcomes="L", interventions="S", max_path_extensions=0)
