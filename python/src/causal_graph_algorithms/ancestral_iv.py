"""Graphical ancestral instruments for a direct arrow in a DAG."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import final

from ._immutable import _ImmutableValue
from ._validation import node_positions, normalize_seeds, require_vertex
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .errors import GraphValidationError
from .separation import d_separated
from .separators import _augmented_reduction, _boundary_reachable


class AncestralInstrumentDomainError(ValueError):
    """The graph or variable roles do not define an ancestral instrument query."""


@final
@dataclass(frozen=True, slots=True)
class AncestralInstrument(_ImmutableValue):
    """One graphically admissible instrument and its conditioning variables."""

    treatment: str
    outcome: str
    instrument: str
    conditioning: tuple[str, ...]


def find_ancestral_instrument(
    graph: DAG,
    treatment: str,
    outcome: str,
    instrument: str,
    *,
    measured: str | Iterable[str] | None = None,
) -> AncestralInstrument | None:
    """Find a conditioning set for a specified candidate and direct arrow.

    The outcome-side nearest separator implements the graphical criterion of
    van der Zander, Textor and Liśkiewicz (2015, Theorem 4.3). Give all vertices,
    including latent ones, in the DAG. The three query vertices must be measured.
    If measured is None, every vertex is measured. A None result means this
    candidate has no conditioning set under the ancestral IV criterion.
    """
    if not isinstance(graph, DAG):
        raise AncestralInstrumentDomainError("ancestral instrument search requires a DAG")
    topology = graph.topology
    positions = node_positions(topology.nodes)
    try:
        roles = {require_vertex(positions, v) for v in (treatment, outcome, instrument)}
        measured_vertices = (
            frozenset(topology.nodes) if measured is None else normalize_seeds(positions, measured)
        )
    except GraphValidationError as error:
        raise AncestralInstrumentDomainError(str(error)) from error
    if len(roles) != 3:
        raise AncestralInstrumentDomainError("treatment, outcome, and instrument must be distinct")
    if not roles <= measured_vertices:
        raise AncestralInstrumentDomainError("treatment, outcome, and instrument must be measured")
    if (treatment, outcome) not in topology.directed:
        raise AncestralInstrumentDomainError("treatment must have a direct arrow to outcome")

    cut = DAG.from_graph(DirectedBidirectedGraph(
        nodes=topology.nodes,
        directed=(edge for edge in topology.directed if edge != (treatment, outcome)),
    ))
    allowed = measured_vertices - topology.directed_descendants_reflexive(outcome) - {instrument}
    relevant, adjacency = _augmented_reduction(cut, frozenset((outcome, instrument)), frozenset())
    blockers = allowed & relevant
    reached = _boundary_reachable(adjacency, frozenset({outcome}), blockers)
    given = blockers & reached
    if instrument in reached or treatment in given or d_separated(cut, treatment, instrument, given):
        return None
    return AncestralInstrument(treatment, outcome, instrument, tuple(
        node for node in topology.nodes if node in given
    ))
