from itertools import combinations, product

import pytest

from causal_graph_algorithms import (
    AncestralInstrumentDomainError,
    DAG,
    DirectedBidirectedGraph,
    d_separated,
    find_ancestral_instrument,
)

from .oracles import m_separated_by_simple_edge_paths


def test_figure_1b_finds_the_measured_common_cause():
    graph = DAG.from_text("W -> Z; W -> U; U -> X; U -> Y; Z -> X; X -> Y")
    witness = find_ancestral_instrument(graph, "X", "Y", "Z", measured=("W", "Z", "X", "Y"))
    assert witness is not None
    assert (witness.treatment, witness.outcome, witness.instrument) == ("X", "Y", "Z")
    assert witness.conditioning == ("W",)
    assert find_ancestral_instrument(graph, "X", "Y", "Z", measured=("Z", "X", "Y")) is None


def test_figure_2_uses_the_outcome_side_nearest_separator():
    # Add Z → X → Y to Figure 2(A). Removing X → Y restores the
    # published Y–Z separation problem, with an irrelevant child X of Z.
    graph = DAG.from_text(
        "A -> Z; B -> Z; A -> C; C -> B; B -> U1; D -> A; "
        "U2 -> D; U1 -> Y; U2 -> Y; Z -> X; X -> Y"
    )
    measured = ("A", "B", "C", "D", "X", "Y", "Z")
    witness = find_ancestral_instrument(graph, "X", "Y", "Z", measured=measured)
    assert witness is not None
    assert set(witness.conditioning) == {"B", "D"}


def test_section_3_conditional_instrument_can_fail_ancestrality():
    graph = DAG.from_text("Z2 -> W; Z1 -> W; Z1 -> X; U -> X; U -> Y; X -> Y")
    measured = ("Z1", "Z2", "W", "X", "Y")
    cut = DAG.from_text("Z2 -> W; Z1 -> W; Z1 -> X; U -> X; U -> Y")
    assert d_separated(cut, "Z2", "Y", ("W",))
    assert not d_separated(cut, "Z2", "X", ("W",))
    assert find_ancestral_instrument(graph, "X", "Y", "Z2", measured=measured) is None
    witness = find_ancestral_instrument(graph, "X", "Y", "Z1", measured=measured)
    assert witness is not None
    assert witness.conditioning == ()


def test_search_deletes_only_the_queried_arrow():
    graph = DAG.from_text("Z -> X; X -> Y; X -> M; M -> Y")
    witness = find_ancestral_instrument(graph, "X", "Y", "Z")
    assert witness is not None
    assert witness.conditioning == ("M",)
    assert find_ancestral_instrument(graph, "X", "Y", "Z", measured=("X", "Y", "Z")) is None


def test_nearest_boundary_can_include_a_measured_parent_of_outcome():
    graph = DAG.from_text("Z -> X; X -> Y; W -> Y")
    witness = find_ancestral_instrument(graph, "X", "Y", "Z")
    assert witness is not None
    assert witness.conditioning == ("W",)


def test_only_outcome_descendants_could_block_the_outcome_to_instrument_path():
    graph = DAG.from_text("X -> Y; X -> Z; Y -> W; W -> Z")
    assert find_ancestral_instrument(graph, "X", "Y", "Z") is None


def test_invalid_graph_and_roles_raise_a_domain_error():
    raw = DirectedBidirectedGraph(nodes=("Z", "X", "Y"), directed=(("Z", "X"), ("X", "Y")))
    graph = DAG.from_graph(raw)
    with pytest.raises(AncestralInstrumentDomainError, match="DAG"):
        find_ancestral_instrument(raw, "X", "Y", "Z")
    with pytest.raises(AncestralInstrumentDomainError, match="arrow"):
        find_ancestral_instrument(graph, "Z", "Y", "X")
    with pytest.raises(AncestralInstrumentDomainError, match="distinct"):
        find_ancestral_instrument(graph, "X", "Y", "X")
    with pytest.raises(AncestralInstrumentDomainError, match="measured"):
        find_ancestral_instrument(graph, "X", "Y", "Z", measured=("X", "Y"))
    with pytest.raises(AncestralInstrumentDomainError, match="unknown vertex"):
        find_ancestral_instrument(graph, "X", "Y", "unknown")


def test_search_agrees_with_enumeration_of_ancestral_conditioning_sets():
    nodes = ("W", "Z", "X", "Y")
    optional = tuple(edge for edge in combinations(nodes, 2) if edge != ("X", "Y"))
    for present in product((False, True), repeat=len(optional)):
        cut_arrows = tuple(edge for edge, keep in zip(optional, present, strict=True) if keep)
        graph = DAG.from_graph(DirectedBidirectedGraph(
            nodes=nodes, directed=(*cut_arrows, ("X", "Y")),
        ))
        cut_atoms = tuple((u, False, v, True) for u, v in cut_arrows)
        original_atoms = (*cut_atoms, ("X", False, "Y", True))
        for observed_covariate in (False, True):
            measured = nodes if observed_covariate else nodes[1:]
            candidates = [()]
            # In this ordering, W can reach Y or Z after the cut only by a direct
            # edge to either endpoint or through Z.
            if observed_covariate and any(
                edge in cut_arrows for edge in (("W", "Z"), ("W", "Y"))
            ):
                candidates.append(("W",))
            admissible = [
                given for given in candidates
                if m_separated_by_simple_edge_paths(nodes, cut_atoms, ("Z",), ("Y",), given)
                and not m_separated_by_simple_edge_paths(
                    nodes, original_atoms, ("Z",), ("X",), given
                )
            ]
            witness = find_ancestral_instrument(graph, "X", "Y", "Z", measured=measured)
            if admissible:
                assert witness is not None
                assert witness.conditioning in admissible
            else:
                assert witness is None
