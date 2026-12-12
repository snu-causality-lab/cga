import pytest

from causal_graph_algorithms.anchor_fci import anchor_fci_graph_stage
from causal_graph_algorithms.conditional_independence import (
    CIDomainError,
    CIStatement,
    SeparationCIOracle,
)
from causal_graph_algorithms.directed_bidirected import AcyclicDirectedBidirectedGraph
from causal_graph_algorithms.endpoint_marked import Mark
from causal_graph_algorithms.separator_search import SearchBudgetExceeded


def test_figure_one_mag_recovers_anchor_triples_and_prescribed_arrowheads() -> None:
    # Ribeiro et al. (2024), Figure 1(a). The oracle is the true graph in
    # the figure. The learned sample PAG in panel (d) uses later RFCI rules.
    mag = AcyclicDirectedBidirectedGraph.from_text(
        "G1 --> A --> C; G2 --> D; G3 --> B --> C; B <-> D; B <-> E; C <-> E"
    )
    result = anchor_fci_graph_stage(
        ("G1", "G2", "G3", "A", "B", "C", "D", "E"),
        SeparationCIOracle(mag),
        anchor_candidates=("G1", "G2", "G3"),
        targets=("A", "B", "C", "D", "E"),
    )
    assert result.anchors == ("G1", "G2", "G3")
    classifications = {vote.triple: vote.classification for vote in result.votes}
    assert classifications[("G1", "A", "C")] == "noncollider"
    assert classifications[("G2", "D", "B")] == "collider"
    assert classifications[("G3", "B", "C")] == "noncollider"
    for anchor, target in (("G1", "A"), ("G2", "D"), ("G3", "B")):
        assert result.graph.edge(anchor, target) == (Mark.CIRCLE, Mark.ARROW)
    assert result.graph.edge("A", "C") == (Mark.CIRCLE, Mark.CIRCLE)


def test_majority_counts_distinct_sets_not_their_adjacency_pool() -> None:
    statements = {
        CIStatement("g", "c"),
        CIStatement("g", "c", ("b",)),
        CIStatement("g", "c", ("b", "d")),
    }
    result = anchor_fci_graph_stage(
        ("g", "b", "c", "d"),
        statements.__contains__,
        anchor_candidates=("g",),
        targets=("b", "c", "d"),
        associated_pairs=(("g", "b"),),
    )
    vote = next(vote for vote in result.votes if vote.triple == ("g", "b", "c"))
    assert vote.separating_set_count == 3
    assert vote.middle_count == 2
    assert vote.classification == "noncollider"
    assert result.anchors == ("g",)


def test_tied_vote_keeps_candidate_out_even_with_association() -> None:
    statements = {CIStatement("g", "c"), CIStatement("g", "c", "b")}
    result = anchor_fci_graph_stage(
        ("g", "b", "c"), statements.__contains__, anchor_candidates="g", targets=("b", "c"),
    )
    assert result.votes[0].classification == "ambiguous"
    assert result.anchors == ()
    assert result.graph.nodes == ("b", "c")


def test_explicit_association_screen_can_exclude_candidate() -> None:
    dag = AcyclicDirectedBidirectedGraph.from_text("g --> b --> c")
    result = anchor_fci_graph_stage(
        ("g", "b", "c"), SeparationCIOracle(dag), anchor_candidates="g", targets=("b", "c"),
        associated_pairs=(),
    )
    assert result.votes[0].classification == "noncollider"
    assert result.anchors == ()


def test_adapted_skeleton_excludes_targets_only_for_anchor_pairs() -> None:
    # Deliberately inconsistent finite-sample decisions make the pruning
    # observable: the unrestricted search removes g1-g2 by conditioning on a.
    # The adapted search retains it even though the oracle gave that decision.
    statements = {
        CIStatement("g1", "g2", "a"),
        CIStatement("g1", "b"),
        CIStatement("g2", "b"),
    }
    result = anchor_fci_graph_stage(
        ("g1", "g2", "a", "b"), statements.__contains__,
        anchor_candidates=("g1", "g2"), targets=("a", "b"),
    )
    assert result.anchors == ("g1", "g2")
    assert result.screening_skeleton.separating_sets[frozenset(("g1", "g2"))] == ("a",)
    assert frozenset(("g1", "g2")) not in result.skeleton.separating_sets
    assert result.graph.edge("g1", "g2") == (Mark.CIRCLE, Mark.CIRCLE)
    assert result.graph.edge("g1", "a") == (Mark.CIRCLE, Mark.ARROW)
    assert result.graph.edge("g1", "b") is None


def test_oracle_budget_shared_across_all_three_stages() -> None:
    calls = []

    def independent(statement):
        calls.append(statement)
        return True

    result = anchor_fci_graph_stage(
        ("g", "b", "c"), independent, anchor_candidates="g", targets=("b", "c"), max_queries=3,
    )
    assert result.oracle_queries == len(calls) == len(set(calls)) == 3
    with pytest.raises(SearchBudgetExceeded, match="max_queries=2"):
        anchor_fci_graph_stage(
            ("g", "b", "c"), independent, anchor_candidates="g", targets=("b", "c"), max_queries=2,
        )


def test_rejects_invalid_groups_and_associated_pairs() -> None:
    with pytest.raises(CIDomainError, match="disjoint"):
        anchor_fci_graph_stage(("g", "a"), lambda _: True, anchor_candidates="g", targets=("g", "a"))
    with pytest.raises(CIDomainError, match="cover"):
        anchor_fci_graph_stage(("g", "a", "b"), lambda _: True, anchor_candidates="g", targets="a")
    with pytest.raises(CIDomainError, match="anchor candidate and a target"):
        anchor_fci_graph_stage(
            ("g", "a"), lambda _: True, anchor_candidates="g", targets="a", associated_pairs=(("a", "g"),),
        )
