"""Noiseless central-node search for a causal tree's root."""

from __future__ import annotations

from collections.abc import Iterable

from ._validation import node_positions, normalize_seeds, require_vertex
from .endpoint_marked import Mark
from .errors import GraphValidationError
from .pdag import CPDAG


def _tree_parents(
    neighbors: dict[str, list[str]], start: str, *, blocked: str | None = None,
) -> dict[str, str]:
    parents = {start: start}
    pending = [start]
    if blocked is not None:
        parents[blocked] = blocked
    while pending:
        current = pending.pop()
        for other in neighbors[current]:
            if other not in parents:
                parents[other] = current
                pending.append(other)
    if blocked is not None:
        del parents[blocked]
    return parents


def _candidate_subtree(
    graph: CPDAG, candidates: str | Iterable[str] | None,
) -> dict[str, list[str]]:
    if not isinstance(graph, CPDAG):
        raise GraphValidationError("tree root search requires a CPDAG")
    raw = graph.topology
    if not raw.nodes or len(raw.edges) != len(raw.nodes) - 1:
        raise GraphValidationError("tree root search requires a nonempty undirected tree")
    neighbors: dict[str, list[str]] = {node: [] for node in raw.nodes}
    for left, left_mark, right, right_mark in raw.edges:
        if left_mark is not Mark.TAIL or right_mark is not Mark.TAIL:
            raise GraphValidationError("tree root search requires undirected edges")
        neighbors[left].append(right)
        neighbors[right].append(left)
    if len(_tree_parents(neighbors, raw.nodes[0])) != len(raw.nodes):
        raise GraphValidationError("tree root search requires a connected tree")
    if candidates is None:
        return neighbors
    retained = normalize_seeds(node_positions(raw.nodes), candidates)
    subtree = {node: [other for other in neighbors[node] if other in retained]
               for node in raw.nodes if node in retained}
    if not subtree or sum(map(len, subtree.values())) != 2 * (len(subtree) - 1):
        raise GraphValidationError("candidate roots must form a nonempty connected subtree")
    return subtree


def select_tree_root_intervention(
    graph: CPDAG, *, candidates: str | Iterable[str] | None = None,
) -> str | None:
    """Select a central vertex for Greenewald et al.'s noiseless Algorithm 2.

    Roots are uniform on the candidate subtree. A returned vertex splits the
    subtree into branches of at most half its size. Ties follow graph order.
    Return None when the root is determined.
    """
    neighbors = _candidate_subtree(graph, candidates)
    if len(neighbors) == 1:
        return None
    start = next(iter(neighbors))
    parents = _tree_parents(neighbors, start)
    sizes = dict.fromkeys(neighbors, 1)
    for node in reversed(tuple(parents)[1:]):
        sizes[parents[node]] += sizes[node]
    half = len(neighbors) // 2
    return next(
        node for node in neighbors
        if len(neighbors) - sizes[node] <= half
        and all(sizes[child] <= half for child in neighbors[node] if parents[child] == node)
    )


def update_tree_root_candidates(
    graph: CPDAG, target: str, *, parent: str | None,
    candidates: str | Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Keep the candidate roots consistent with noiseless singleton feedback."""
    neighbors = _candidate_subtree(graph, candidates)
    target = require_vertex(node_positions(tuple(neighbors)), target)
    if parent is None:
        return (target,)
    if parent not in neighbors[target]:
        raise GraphValidationError("feedback parent must be adjacent in the candidate subtree")
    branch = _tree_parents(neighbors, parent, blocked=target)
    return tuple(node for node in neighbors if node in branch)
