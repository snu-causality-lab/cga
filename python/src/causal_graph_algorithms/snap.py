"""The marginal screening round of Schubert, Claassen and Magliacane (2025)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ._immutable import _ImmutableValue
from ._validation import node_positions, normalize_seeds
from .conditional_independence import CachedCIOracle, CIOracle
from .endpoint_marked import EndpointMarkedGraph
from .pc_stable import _orient_pc_colliders, _pc_search_nodes, pc_stable_skeleton
from .subgraph import induced_subgraph


@dataclass(frozen=True, slots=True)
class SNAPZeroResult(_ImmutableValue):
    """Retained vertices and their partially oriented screening graph."""

    retained: tuple[str, ...]
    graph: EndpointMarkedGraph


def snap_zero(
    nodes: Iterable[str], oracle: CIOracle, *, targets: str | Iterable[str],
) -> SNAPZeroResult:
    """Run SNAP(0), the marginal-CI prefilter in Algorithm 1.

    The oracle guarantees assume causal sufficiency and faithfulness.
    Mark the unshielded collider heads after removing marginally
    independent pairs. Keep all vertices with a possibly directed path to
    at least one target, including targets. The partial graph can contain
    bidirected marks on spurious edges.
    """
    # Validate the selector before querying the oracle.
    ordered = _pc_search_nodes(nodes, oracle)
    selected = normalize_seeds(node_positions(ordered), targets)
    pair_count = len(ordered) * (len(ordered) - 1) // 2
    cached = CachedCIOracle(oracle, max_entries=max(1, pair_count))
    marginal = pc_stable_skeleton(ordered, cached, max_conditioning_size=0)
    oriented = _orient_pc_colliders(marginal.skeleton, marginal.separating_sets)
    keep = oriented.possible_ancestors_reflexive(selected)
    graph = induced_subgraph(oriented, keep)
    return SNAPZeroResult(graph.nodes, graph)
