"""Constrained front-door adjustment in DAGs (Wienöbst et al., AAAI 2024)."""
from __future__ import annotations

from collections.abc import Iterable

from ._validation import node_positions, normalize_seeds
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .errors import GraphValidationError


class FrontdoorAdjustmentDomainError(ValueError):
    """Malformed front-door adjustment query or unsupported graph type."""


def _vertices(positions: dict[str, int], seeds: str | Iterable[str]) -> frozenset[str]:
    try:
        return normalize_seeds(positions, seeds)
    except GraphValidationError as error:
        raise FrontdoorAdjustmentDomainError(str(error)) from error


def _query(
    graph: DAG,
    interventions: str | Iterable[str],
    outcomes: str | Iterable[str],
) -> tuple[dict[str, int], frozenset[str], frozenset[str]]:
    if not isinstance(graph, DAG):
        raise FrontdoorAdjustmentDomainError("front-door adjustment requires a DAG")
    positions = node_positions(graph.topology.nodes)
    x = _vertices(positions, interventions)
    y = _vertices(positions, outcomes)
    if not x or not y or x & y:
        raise FrontdoorAdjustmentDomainError("interventions and outcomes must be nonempty and disjoint")
    return positions, x, y


def _treatment_backdoor_reachable(
    parents: dict[str, list[str]],
    children: dict[str, list[str]],
    interventions: frozenset[str],
) -> set[str]:
    """Return vertices d-connected to X after removing edges out of X (FD2)."""
    # True represents arrival from a child and False arrival from a parent.
    pending = [(vertex, True) for vertex in interventions]
    seen: set[tuple[str, bool]] = set()
    while pending:
        vertex, from_child = pending.pop()
        state = (vertex, from_child)
        if state in seen:
            continue
        seen.add(state)
        if vertex not in interventions:
            pending.extend((child, False) for child in children[vertex])
        if from_child:
            pending.extend((parent, True) for parent in parents[vertex] if parent not in interventions)
    return {vertex for vertex, _ in seen}


def _largest_without_backdoors(
    parents: dict[str, list[str]],
    children: dict[str, list[str]],
    interventions: frozenset[str],
    outcomes: frozenset[str],
    eligible: frozenset[str],
) -> frozenset[str]:
    """Apply Algorithm 1 to the vertices already satisfying FD2."""
    forbidden = set(parents) - eligible
    deferred: set[str] = set()
    seen: set[tuple[str, bool]] = set()
    pending = [(vertex, True) for vertex in outcomes]
    while pending:
        vertex, from_child = pending.pop()
        state = (vertex, from_child)
        if state in seen:
            continue
        seen.add(state)
        forbidden.add(vertex)
        # A treatment blocks noncollider traversals. A walk through a treatment
        # collider would already disqualify its candidate under FD2 (Appendix B).
        if vertex in interventions:
            continue
        pending.extend((child, False) for child in children[vertex])
        if from_child:
            for parent in parents[vertex]:
                if parent in forbidden:
                    pending.append((parent, True))
                else:
                    deferred.add(parent)
        elif vertex in deferred:
            # The backward search reached this vertex earlier via a child.
            # Now that the vertex is forbidden, resume from that arrival state.
            pending.append((vertex, True))
    return eligible - forbidden


def _has_unblocked_directed_path(
    children: dict[str, list[str]],
    interventions: frozenset[str],
    outcomes: frozenset[str],
    adjustment: frozenset[str],
) -> bool:
    reached = set(interventions)
    pending = list(interventions)
    while pending:
        for child in children[pending.pop()]:
            if child in outcomes:
                return True
            if child not in reached and child not in adjustment:
                reached.add(child)
                pending.append(child)
    return False


def _find(
    topology: DirectedBidirectedGraph,
    x: frozenset[str],
    y: frozenset[str],
    required: frozenset[str],
    allowed: frozenset[str],
) -> frozenset[str] | None:
    parents: dict[str, list[str]] = {vertex: [] for vertex in topology.nodes}
    children: dict[str, list[str]] = {vertex: [] for vertex in topology.nodes}
    for source, target in topology.directed:
        children[source].append(target)
        parents[target].append(source)

    eligible = allowed - _treatment_backdoor_reachable(parents, children, x)
    adjustment = _largest_without_backdoors(parents, children, x, y, eligible)
    if not required <= adjustment or _has_unblocked_directed_path(children, x, y, adjustment):
        return None
    return adjustment


def find_frontdoor_adjustment_set(
    graph: DAG,
    *,
    interventions: str | Iterable[str],
    outcomes: str | Iterable[str],
    required: str | Iterable[str] = (),
    allowed: str | Iterable[str] | None = None,
) -> frozenset[str] | None:
    """Return the largest front-door set under the constraints, or ``None``.

    Implements Algorithms 1–2 of Wienöbst, van der Zander and Liśkiewicz
    (2024) in O(|V| + |E|) graph time. With no allowed set specified, all
    non-endpoint vertices are eligible candidates. Keep latent vertices in the
    graph and pass an explicit allowed set of observable candidates.
    """
    positions, x, y = _query(graph, interventions, outcomes)
    i = _vertices(positions, required)
    r = (frozenset(positions) - x - y if allowed is None else _vertices(positions, allowed))
    if (i | r) & (x | y) or not i <= r:
        raise FrontdoorAdjustmentDomainError("require I ⊆ R, with both excluding query endpoints")
    return _find(graph.topology, x, y, i, r)


def frontdoor_adjustment_set_is_valid(
    graph: DAG,
    *,
    interventions: str | Iterable[str],
    outcomes: str | Iterable[str],
    adjustment: str | Iterable[str],
) -> bool:
    """Check the front-door criterion for the supplied set as a whole."""
    positions, x, y = _query(graph, interventions, outcomes)
    z = _vertices(positions, adjustment)
    return not z & (x | y) and _find(graph.topology, x, y, z, z) is not None
