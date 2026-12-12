"""Parent-set invariance operations used in UT-IGSP."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeAlias

from ._validation import node_positions, normalize_seeds
from .directed_bidirected import DAG
from .errors import GraphValidationError
from .intervention_verification import covered_edges


_InvarianceOracle: TypeAlias = Callable[[int, str, tuple[str, ...]], bool]


def _known_regimes(
    graph: DAG, known_targets: Iterable[str | Iterable[str]],
) -> tuple[frozenset[str], ...]:
    if not isinstance(graph, DAG):
        raise GraphValidationError("UT-IGSP primitives require a candidate DAG")
    if isinstance(known_targets, (str, bytes)):
        raise GraphValidationError("provide a sequence of known target sets")
    positions = node_positions(graph.topology.nodes)
    try:
        return tuple(normalize_seeds(positions, regime) for regime in known_targets)
    except TypeError as error:
        raise GraphValidationError("known target sets must be iterable") from error


def _parent_invariance(
    graph: DAG, invariant: _InvarianceOracle,
) -> Callable[[int, str], bool]:
    if not callable(invariant):
        raise GraphValidationError("provide a conditional-invariance oracle")
    topology = graph.topology
    positions = node_positions(topology.nodes)
    parents = {
        vertex: tuple(sorted(topology.directed_parents(vertex), key=positions.__getitem__))
        for vertex in topology.nodes
    }

    def check(regime: int, vertex: str) -> bool:
        result = invariant(regime, vertex, parents[vertex])
        if not isinstance(result, bool):
            raise GraphValidationError("the invariance oracle must return a boolean")
        return result

    return check


def infer_intervention_targets(
    graph: DAG, invariant: _InvarianceOracle, *,
    known_targets: Iterable[str | Iterable[str]],
) -> tuple[tuple[str, ...], ...]:
    """Return the candidate-DAG target sets in Squires et al. (2020), §4.2.

    In UT-IGSP the supplied candidate is the minimal I-MAP for a permutation.

    Each position of ``known_targets`` describes one experimental regime.
    Use an empty set when its targets are wholly unknown. The oracle
    receives its zero-based position, a vertex, and its graph-ordered
    parents. True indicates an invariant conditional against observation.
    """
    regimes = _known_regimes(graph, known_targets)
    check = _parent_invariance(graph, invariant)
    return tuple(
        tuple(vertex for vertex in graph.topology.nodes if vertex in known or not check(index, vertex))
        for index, known in enumerate(regimes)
    )


def intervention_covered_edges(
    graph: DAG, invariant: _InvarianceOracle, *,
    known_targets: Iterable[str | Iterable[str]],
) -> tuple[tuple[str, str], ...]:
    """Return the covered arrows satisfying Squires et al. (2020), Definition 1.

    For every regime where the source is a known target, the destination's
    conditional on its current parents must differ from the observational
    conditional. The oracle and known-target tuples follow the target
    inference contract.
    """
    regimes = _known_regimes(graph, known_targets)
    check = _parent_invariance(graph, invariant)
    return tuple(
        (source, target) for source, target in covered_edges(graph)
        if all(not check(index, target) for index, known in enumerate(regimes) if source in known)
    )
