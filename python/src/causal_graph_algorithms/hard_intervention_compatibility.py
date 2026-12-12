"""Check a common causal graph against partially overlapping hard experiments."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ._validation import node_positions, normalize_seeds
from .admg_projection import admg_to_mag
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .equivalence import mag_markov_equivalent
from .errors import GraphValidationError
from .maximality import MaximalAncestralGraph
from .projection import latent_projection


def _topology(graph: AcyclicDirectedBidirectedGraph | DAG) -> DirectedBidirectedGraph:
    if not isinstance(graph, (AcyclicDirectedBidirectedGraph, DAG)):
        raise GraphValidationError("hard intervention compatibility requires a validated DAG or ADMG")
    return graph.topology


def _marginal_mag(
    topology: DirectedBidirectedGraph, observed: frozenset[str], targets: frozenset[str],
) -> MaximalAncestralGraph:
    intervened = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=topology.nodes,
        directed=((a, b) for a, b in topology.directed if b not in targets),
        bidirected=((a, b) for a, b in topology.bidirected if a not in targets and b not in targets),
    ))
    return admg_to_mag(latent_projection(intervened, observed))


def hard_intervention_marginal_mag(
    graph: AcyclicDirectedBidirectedGraph | DAG,
    observed: str | Iterable[str],
    *,
    targets: str | Iterable[str] = (),
) -> MaximalAncestralGraph:
    """Mutilate a supplied causal graph and retain its MAG on the measured labels.

    Surgery removes arrows into a target and bidirected edges incident to
    a target before marginalization. All labels are in the candidate graph.
    The transform also accepts targets outside the measured set.
    """
    topology = _topology(graph)
    positions = node_positions(topology.nodes)
    return _marginal_mag(
        topology, normalize_seeds(positions, observed), normalize_seeds(positions, targets),
    )


@dataclass(frozen=True, slots=True)
class HardInterventionRegimeMismatch:
    """A zero-based experiment index and the two Markov-inequivalent MAGs."""

    regime_index: int
    targets: tuple[str, ...]
    reference: MaximalAncestralGraph
    implied: MaximalAncestralGraph


def find_hard_intervention_regime_mismatches(
    graph: AcyclicDirectedBidirectedGraph | DAG,
    regimes: Iterable[tuple[str | Iterable[str], MaximalAncestralGraph]],
) -> tuple[HardInterventionRegimeMismatch, ...]:
    """Find each supplied experiment whose MAG class rules out the candidate.

    Supply (targets, reference MAG) pairs, including any observational
    regime with empty targets. Each reference's labels give its measured
    set. Definition 11 and Theorem 14 of Triantafillou and Tsamardinos
    (2015) assume every target is measured. This function also compares
    the implied and supplied independence models with unmeasured targets
    by applying the same graph surgery and projection.
    """
    topology = _topology(graph)
    positions = node_positions(topology.nodes)
    try:
        rows = iter(regimes)
    except TypeError as error:
        raise GraphValidationError("hard intervention regimes must be iterable") from error
    mismatches = []
    for index, row in enumerate(rows):
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise GraphValidationError("supply each regime as a targets and reference MAG pair")
        target_labels, reference = row
        if not isinstance(reference, MaximalAncestralGraph):
            raise GraphValidationError("a hard intervention regime requires a reference MAG")
        targets = normalize_seeds(positions, target_labels)
        observed = normalize_seeds(positions, reference.topology.nodes)
        implied = _marginal_mag(topology, observed, targets)
        if not mag_markov_equivalent(reference, implied):
            ordered = tuple(node for node in positions if node in targets)
            mismatches.append(HardInterventionRegimeMismatch(index, ordered, reference, implied))
    return tuple(mismatches)
