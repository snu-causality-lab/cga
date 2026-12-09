"""Tiered background knowledge for observational CPDAGs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set

from ._validation import normalize_nodes
from .errors import GraphValidationError
from .meek import meek_closure
from .pdag import BackgroundKnowledge, CPDAG, MPDAG, NoConsistentExtension, PDAGDomainError


def tiered_mpdag(
    graph: CPDAG, tiers: Iterable[Iterable[str]],
) -> MPDAG | NoConsistentExtension:
    """Restrict a CPDAG using tiers ordered from earliest to latest.

    Each nonempty tier contains distinct vertices and the tiers together
    partition the complete vertex set. Vertices in the same tier have no
    relative order. The returned MPDAG retains precisely the DAGs with no
    later-to-earlier arrow. Inconsistent tier constraints return
    `NoConsistentExtension`.
    """
    if not isinstance(graph, CPDAG):
        raise PDAGDomainError("tiered orientation requires a validated CPDAG")
    if isinstance(tiers, (str, bytes, Mapping, Set)):
        raise PDAGDomainError("tiers must be an ordered iterable of vertex groups")
    try:
        ordered_tiers = iter(tiers)
    except TypeError as error:
        raise PDAGDomainError("tiers must be an ordered iterable of vertex groups") from error

    rank: dict[str, int] = {}
    for index, tier in enumerate(ordered_tiers):
        if isinstance(tier, (str, bytes, Mapping)):
            raise PDAGDomainError("each tier must be a nonempty iterable of vertex labels")
        try:
            vertices = normalize_nodes(tier)
        except GraphValidationError as error:
            raise PDAGDomainError(str(error)) from error
        if not vertices:
            raise PDAGDomainError("tiers must be nonempty")
        if any(vertex in rank for vertex in vertices):
            raise PDAGDomainError("each vertex must belong to exactly one tier")
        rank.update(dict.fromkeys(vertices, index))

    if rank.keys() != set(graph.topology.nodes):
        raise PDAGDomainError("tiers must contain every CPDAG vertex exactly once")

    # The skeleton is fixed, so only its existing adjacencies can conflict
    # with a forbidden direction. Keep compelled edges in this check as well.
    forbidden = []
    for left, _, right, _ in graph.topology.edges:
        if rank[left] < rank[right]:
            forbidden.append((right, left))
        elif rank[right] < rank[left]:
            forbidden.append((left, right))

    return meek_closure(graph, knowledge=BackgroundKnowledge(forbidden=forbidden))
