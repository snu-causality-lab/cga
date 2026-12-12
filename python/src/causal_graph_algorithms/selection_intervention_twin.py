"""Interventional twin graphs for pre-intervention selection (Dai et al., 2025)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import comb

from ._validation import node_positions, normalize_seeds
from .ancestral import AncestralGraph
from .ancestral_transform import ancestral_marginal_condition_transform
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .maximality import MaximalAncestralGraph
from .separator_search import SearchBudgetExceeded


@dataclass(frozen=True, slots=True)
class InterventionalTwinGraph:
    graph: DAG
    indicator: str
    observed: tuple[str, ...]
    conditioned: tuple[str, ...]
    basal_copies: tuple[tuple[str, str], ...]
    shared_noise: tuple[tuple[str, str], ...]


def _allocate_name(used: set[str], preferred: str) -> str:
    label = preferred
    index = 1
    while label in used:
        label = f"{preferred}_{index}"
        index += 1
    used.add(label)
    return label


def interventional_twin_graph(
    graph: DAG, *, targets: str | Iterable[str], selection: str | Iterable[str] = (),
) -> InterventionalTwinGraph:
    """Build Definition 1 with selected sinks and otherwise observed input vertices.

    Selection vertices keep their original labels as conditioned basal sinks.
    The affected observed vertices get basal copies and shared noise roots.
    Targets still have their original system parents and receive the new
    indicator parent, as in the soft-mechanism graph.
    """
    if not isinstance(graph, DAG):
        raise GraphValidationError("an interventional twin graph requires a DAG")
    topology = graph.topology
    positions = node_positions(topology.nodes)
    selection_set = normalize_seeds(positions, selection)
    target_set = normalize_seeds(positions, targets)
    if target_set & selection_set:
        raise GraphValidationError("intervention targets and selection vertices must be disjoint")
    if any(topology.directed_children(vertex) for vertex in selection_set):
        raise GraphValidationError("selection vertices must be sinks")

    system = tuple(vertex for vertex in topology.nodes if vertex not in selection_set)
    conditioned = tuple(vertex for vertex in topology.nodes if vertex in selection_set)
    affected = topology.directed_descendants_reflexive(target_set)
    affected_system = tuple(vertex for vertex in system if vertex in affected)
    used = set(positions)
    indicator = _allocate_name(used, "__intervention")
    basal = {vertex: _allocate_name(used, f"__basal_{vertex}") for vertex in affected_system}
    noise = {vertex: _allocate_name(used, f"__noise_{vertex}") for vertex in affected_system}

    arrows = {(a, b) for a, b in topology.directed if b not in selection_set}
    arrows.update(
        (basal.get(a, a), basal.get(b, b))
        for a, b in topology.directed if b in basal or b in selection_set
    )
    arrows.update((indicator, vertex) for vertex in target_set)
    for vertex in affected_system:
        arrows.update(((noise[vertex], vertex), (noise[vertex], basal[vertex])))
    observed = (*system, indicator)
    twin = DAG.from_graph(DirectedBidirectedGraph(
        nodes=(*observed, *conditioned, *basal.values(), *noise.values()), directed=arrows,
    ))
    return InterventionalTwinGraph(
        twin, indicator, observed, conditioned, tuple(basal.items()), tuple(noise.items()),
    )


def project_interventional_twin_graph(
    twin: InterventionalTwinGraph, *, max_observed_pairs: int = 100_000,
) -> MaximalAncestralGraph:
    """Condition on basal selection and marginalize copies and noise.

    The budget bounds the number of observed vertex pairs examined by the
    Richardson–Spirtes transform used in Dai et al., Definitions 3–4.
    """
    if not isinstance(twin, InterventionalTwinGraph):
        raise GraphValidationError("projection requires an interventional twin graph")
    if type(max_observed_pairs) is not int or max_observed_pairs < 1:
        raise GraphValidationError("max_observed_pairs must be a positive integer")
    if comb(len(twin.observed), 2) > max_observed_pairs:
        raise SearchBudgetExceeded(f"projected pairs exceed max_observed_pairs={max_observed_pairs}")
    topology = twin.graph.topology
    latent = set(topology.nodes) - set(twin.observed) - set(twin.conditioned)
    ancestral = AncestralGraph.from_graph(EndpointMarkedGraph(
        nodes=topology.nodes, edges=((a, Mark.TAIL, b, Mark.ARROW) for a, b in topology.directed),
    ))
    return ancestral_marginal_condition_transform(
        ancestral, conditioned=twin.conditioned, marginalized=latent,
    )
