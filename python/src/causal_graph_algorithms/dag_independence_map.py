"""Witnesses for ordered containment of graphical DAG independences."""

from __future__ import annotations

from dataclasses import dataclass

from .directed_bidirected import DAG
from .errors import SeparationDomainError
from .identification import _topological_order
from .separation import d_separated_sets


@dataclass(frozen=True, slots=True)
class DAGIndependenceMapViolation:
    """A singleton d-separation in the candidate and d-connection in the reference."""

    left: str
    right: str
    conditioned_on: tuple[str, ...]


def find_dag_independence_map_violation(
    reference: DAG, candidate: DAG,
) -> DAGIndependenceMapViolation | None:
    """Find a violation of CI(candidate) ⊆ CI(reference), if one exists.

    Use the candidate's ordered local Markov basis to decide the same
    independence-map relation characterized by Nandy et al. (2018),
    Theorem 4.1. Both graphs must have the same labeled vertices.
    """
    if not isinstance(reference, DAG) or not isinstance(candidate, DAG):
        raise SeparationDomainError("independence maps require two DAG views")
    if set(reference.topology.nodes) != set(candidate.topology.nodes):
        raise SeparationDomainError("independence maps require the same labeled vertices")

    order = _topological_order(candidate.topology)
    for index, vertex in enumerate(order):
        parents = candidate.topology.directed_parents(vertex)
        earlier = order[:index]
        conditioned_on = tuple(node for node in earlier if node in parents)
        nonparents = tuple(node for node in earlier if node not in parents)
        if not nonparents or d_separated_sets(reference, nonparents, vertex, conditioned_on):
            continue
        for other in nonparents:
            if not d_separated_sets(reference, other, vertex, conditioned_on):
                return DAGIndependenceMapViolation(other, vertex, conditioned_on)
        raise AssertionError("a d-connected endpoint set must contain a d-connected vertex")
    return None
