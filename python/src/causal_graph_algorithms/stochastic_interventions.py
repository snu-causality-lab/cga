"""Graph conditions for a change of stochastic-intervention regimes."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeAlias

from ._validation import node_positions, normalize_seeds
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .errors import GraphValidationError
from .separation import m_separated_sets

_RegimeDiagram: TypeAlias = AcyclicDirectedBidirectedGraph | DAG


def stochastic_rule_two_checks(
    before: _RegimeDiagram,
    after: _RegimeDiagram,
    *,
    outcome: str | Iterable[str],
    changed: str | Iterable[str],
    given: str | Iterable[str] = (),
) -> tuple[bool, bool]:
    """Check Theorem 1 Rule 2 of Correa and Bareinboim (2020).

    The input diagrams describe the two regimes, including any regime
    indicators. Represent an inactive indicator as an isolated vertex.
    Changes may affect parents and latent inputs of the observed targets
    in "changed". The two results follow the order of the input diagrams.
    Each search cuts outgoing directed arrows of those targets and keeps
    the bidirected arcs.

    Applying the rule to probabilities also requires compatible regime
    mechanisms and positive support for the conditioning assignments.
    """
    if not isinstance(before, (AcyclicDirectedBidirectedGraph, DAG)) or not isinstance(
        after, (AcyclicDirectedBidirectedGraph, DAG)
    ):
        raise GraphValidationError("stochastic Rule 2 requires acyclic regime diagrams")

    left = before.topology
    right = after.topology
    if set(left.nodes) != set(right.nodes):
        raise GraphValidationError("the regime diagrams must describe the same vertices")

    positions = node_positions(left.nodes)
    targets = normalize_seeds(positions, changed)
    outcomes = normalize_seeds(positions, outcome)
    conditioning = normalize_seeds(positions, given)

    differing_arrows = set(left.directed).symmetric_difference(right.directed)
    differing_arcs = {frozenset(edge) for edge in left.bidirected}.symmetric_difference(
        frozenset(edge) for edge in right.bidirected
    )
    if any(target not in targets for _, target in differing_arrows) or any(
        targets.isdisjoint(edge) for edge in differing_arcs
    ):
        raise GraphValidationError("regime diagrams differ outside the changed targets")

    def check(diagram: DirectedBidirectedGraph) -> bool:
        cut = AcyclicDirectedBidirectedGraph.from_graph(
            DirectedBidirectedGraph(
                nodes=diagram.nodes,
                directed=(edge for edge in diagram.directed if edge[0] not in targets),
                bidirected=diagram.bidirected,
            )
        )
        return m_separated_sets(cut, outcomes, targets, conditioning)

    return check(left), check(right)
