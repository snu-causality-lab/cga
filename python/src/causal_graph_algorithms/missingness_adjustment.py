"""The Saadati–Tian graphical m-adjustment criterion."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations

from ._validation import node_positions, normalize_seeds
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DirectedBidirectedGraph
from .errors import GraphValidationError
from .missingness import MissingnessGraph
from .selection_recovery import RecoveryGraph, _proper_backdoor
from .separation import m_separated_sets


@dataclass(frozen=True, slots=True)
class _MAdjustmentQuery:
    graph: MissingnessGraph
    treatment: frozenset[str]
    outcome: frozenset[str]
    candidates: frozenset[str]
    forbidden: frozenset[str]
    proper_backdoor: RecoveryGraph
    incoming_cut: AcyclicDirectedBidirectedGraph
    outgoing_cut: AcyclicDirectedBidirectedGraph

    def accepts(self, adjustment: frozenset[str]) -> bool:
        if adjustment & self.forbidden:
            return False
        measured_together = self.treatment | self.outcome | adjustment
        responses = frozenset(
            response for variable, response in self.graph.response_pairs
            if variable in measured_together
        )
        if not m_separated_sets(
            self.proper_backdoor, self.treatment, self.outcome, adjustment | responses,
        ):
            return False
        if not responses:
            return True
        if not m_separated_sets(self.incoming_cut, self.outcome, responses, self.treatment):
            return False
        ancestors = self.treatment & self.graph.topology.directed_ancestors_reflexive(responses)
        return not ancestors or m_separated_sets(self.outgoing_cut, ancestors, self.outcome)


def _prepare(
    graph: MissingnessGraph, treatment: str | Iterable[str], outcome: str | Iterable[str],
) -> _MAdjustmentQuery:
    if not isinstance(graph, MissingnessGraph):
        raise GraphValidationError("m-adjustment requires a missingness graph")
    raw = graph.topology
    positions = node_positions(raw.nodes)
    x = normalize_seeds(positions, treatment)
    y = normalize_seeds(positions, outcome)
    substantive = frozenset(positions) - {response for _, response in graph.response_pairs}
    if not x or not y or x & y or not (x | y) <= substantive:
        raise GraphValidationError("treatment and outcome must be disjoint nonempty substantive sets")

    incoming = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=raw.nodes,
        directed=((a, b) for a, b in raw.directed if b not in x),
        bidirected=((a, b) for a, b in raw.bidirected if a not in x and b not in x),
    ))
    outgoing = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=raw.nodes,
        directed=((a, b) for a, b in raw.directed if a not in x),
        bidirected=raw.bidirected,
    ))
    cut = incoming.topology
    causal_nodes = (
        (cut.directed_descendants_reflexive(x) - x) & cut.directed_ancestors_reflexive(y)
    )
    # Definition 8 takes the outer descendants in the original graph.
    forbidden = raw.directed_descendants_reflexive(causal_nodes)
    backdoor, _ = _proper_backdoor(AcyclicDirectedBidirectedGraph.from_graph(raw), x, y)
    return _MAdjustmentQuery(graph, x, y, substantive - x - y, forbidden, backdoor, incoming, outgoing)


def m_adjustment_set_is_valid(
    graph: MissingnessGraph, treatment: str | Iterable[str], outcome: str | Iterable[str],
    adjustment: str | Iterable[str] = (),
) -> bool:
    """Test Definition 8 of Saadati and Tian (2019) on a missingness DAG or ADMG."""
    query = _prepare(graph, treatment, outcome)
    vertices = normalize_seeds(node_positions(graph.topology.nodes), adjustment)
    if not vertices <= query.candidates:
        raise GraphValidationError("adjustment must contain only substantive nonquery vertices")
    return query.accepts(vertices)


def iter_m_adjustment_sets(
    graph: MissingnessGraph, treatment: str | Iterable[str], outcome: str | Iterable[str],
    *, allowed: str | Iterable[str] | None = None,
) -> Iterator[tuple[str, ...]]:
    """List sets satisfying Definition 8 by exact subset search.

    The allowed vertices are substantive nonquery variables. Sets are yielded
    by size and then graph order. The search may take exponential time, including
    on graphs with no valid set.
    """
    query = _prepare(graph, treatment, outcome)
    positions = node_positions(graph.topology.nodes)
    eligible = query.candidates if allowed is None else normalize_seeds(positions, allowed)
    if not eligible <= query.candidates:
        raise GraphValidationError("allowed vertices must be substantive nonquery vertices")
    eligible -= query.forbidden
    ordered = tuple(vertex for vertex in positions if vertex in eligible)
    for size in range(len(ordered) + 1):
        for candidate in combinations(ordered, size):
            if query.accepts(frozenset(candidate)):
                yield candidate
