"""Intervention-oracle Meek separators and directed subset search."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from random import Random

from ._validation import node_positions, normalize_pair
from .active_design import PerfectInterventionState
from .adaptive_intervention import balanced_clique_separator, undirected_chain_components
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .pdag import PDAG
from .subgraph import induced_subgraph

_SingletonOracle = Callable[[tuple[str, ...]], Iterable[tuple[str, str]]]


@dataclass(frozen=True, slots=True)
class MeekSeparatorResult:
    """A halving certificate, actual singleton probes, and updated state."""

    separator: tuple[str, ...]
    probes: tuple[str, ...]
    state: PerfectInterventionState


def _largest_component(graph: PDAG) -> EndpointMarkedGraph | None:
    return max(undirected_chain_components(graph), key=lambda g: len(g.nodes), default=None)


def _find_separator(
    state: PerfectInterventionState,
    component: EndpointMarkedGraph,
    oracle: _SingletonOracle,
    rng: Random,
) -> MeekSeparatorResult:
    candidates = balanced_clique_separator(component)
    half = len(component.nodes) // 2
    lower: str | None = None
    upper: str | None = None
    reports: dict[str, tuple[tuple[str, str], ...]] = {}
    updated = state
    while candidates:
        pivot = rng.choice(candidates)
        reports[pivot] = tuple(oracle((pivot,)))
        # Each binary-search predicate uses the response to this singleton
        # alone, while the returned state retains every actual probe.
        singleton = state.observe((pivot,), (reports[pivot],))
        updated = singleton if updated is state else updated.observe((pivot,), (reports[pivot],))
        topology = induced_subgraph(singleton.essential_graph.topology, component.nodes)
        largest = _largest_component(PDAG.from_graph(topology))
        if largest is None or len(largest.nodes) <= half:
            return MeekSeparatorResult((pivot,), tuple(reports), updated)
        descendants = topology.directed_descendants_strict(pivot)
        if descendants.intersection(largest.nodes):
            lower = pivot
            keep = topology.directed_children(pivot)
        else:
            upper = pivot
            keep = topology.directed_parents(pivot)
        candidates = tuple(v for v in candidates if v in keep)

    if lower is None:
        raise GraphValidationError("intervention outcomes did not locate a lower separator pivot")
    certificate = (lower,) if upper is None else (lower, upper)
    certified = state.observe(certificate, (reports[v] for v in certificate))
    topology = induced_subgraph(certified.essential_graph.topology, component.nodes)
    largest = _largest_component(PDAG.from_graph(topology))
    if largest is not None and len(largest.nodes) > half:
        raise GraphValidationError("intervention outcomes did not produce a halving separator")
    return MeekSeparatorResult(certificate, tuple(reports), updated)


def find_meek_separator(
    state: PerfectInterventionState,
    oracle: _SingletonOracle,
    *,
    rng: Random | None = None,
) -> MeekSeparatorResult:
    """Find a half-Meek separator for the largest unresolved chain component.

    This is the randomized clique search of Shiragur, Zhang and Uhler (2023),
    Algorithm 1. The oracle receives a singleton target tuple and supplies
    every arrow crossing its cut. The certificate has at most two vertices,
    each standing for a separate experiment. The full probe sequence can be
    longer. For a fully resolved state both tuples are empty.
    """
    if not isinstance(state, PerfectInterventionState):
        raise GraphValidationError("Meek separator search requires a perfect intervention state")
    component = _largest_component(state.essential_graph)
    if component is None:
        return MeekSeparatorResult((), (), state)
    return _find_separator(state, component, oracle, rng if rng is not None else Random())


@dataclass(frozen=True, slots=True)
class MeekSubsetSearchResult:
    """Requested arrow orientations and results of the singleton probes."""

    orientations: tuple[tuple[str, str], ...]
    probes: tuple[str, ...]
    state: PerfectInterventionState


def search_target_arrows(
    state: PerfectInterventionState,
    edges: Iterable[tuple[str, str]],
    oracle: _SingletonOracle,
    *,
    rng: Random | None = None,
) -> MeekSubsetSearchResult:
    """Orient requested skeleton edges via the Meek separators of Algorithm 2.

    The order of the supplied endpoints does not assert a direction. The
    search probes only unresolved chain components containing a requested
    undirected edge. Oracle input and output follow `find_meek_separator`.
    """
    if not isinstance(state, PerfectInterventionState):
        raise GraphValidationError("target-arrow search requires a perfect intervention state")
    positions = node_positions(state.nodes)
    requested: set[tuple[str, str]] = set()
    for edge in edges:
        u, v = normalize_pair(edge, positions, relation="target")
        if state.essential_graph.topology.edge(u, v) is None:
            raise GraphValidationError("each target must be an edge of the skeleton")
        requested.add((u, v) if positions[u] < positions[v] else (v, u))

    random = rng if rng is not None else Random()
    probes: list[str] = []
    while True:
        component = next((
            g for g in undirected_chain_components(state.essential_graph)
            if any((u, v) in requested for u, _, v, _ in g.edges)
        ), None)
        if component is None:
            break
        result = _find_separator(state, component, oracle, random)
        probes.extend(result.probes)
        state = result.state

    topology = state.essential_graph.topology
    ordered = sorted(requested, key=lambda edge: (positions[edge[0]], positions[edge[1]]))
    arrows = tuple(
        (u, v) if topology.edge(u, v) == (Mark.TAIL, Mark.ARROW) else (v, u)
        for u, v in ordered
    )
    return MeekSubsetSearchResult(arrows, tuple(probes), state)
