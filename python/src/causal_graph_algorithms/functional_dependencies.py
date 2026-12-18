"""Functional conditioning closure and projection in an explicitly specified DAG."""

from __future__ import annotations

from collections.abc import Iterable

from ._validation import node_positions, normalize_seeds
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .errors import IdentificationDomainError
from .identification import IdentificationResult, _topological_order, identify_causal_effect
from .projection import latent_projection


def _functional_vertices(
    graph: DAG, functional: str | Iterable[str],
) -> frozenset[str]:
    if not isinstance(graph, DAG):
        raise IdentificationDomainError("functional dependencies require an explicit DAG view")
    vertices = normalize_seeds(node_positions(graph.topology.nodes), functional)
    if vertices.difference(target for _, target in graph.topology.directed):
        raise IdentificationDomainError("the functional-variable model excludes root vertices")
    return vertices


def functional_conditioning_closure(
    graph: DAG,
    functional: str | Iterable[str],
    conditioned: str | Iterable[str] = (),
) -> frozenset[str]:
    """Return the least conditioning closure in Chen–Darwiche (2024), Proposition 10.

    Include a declared functional vertex as soon as its parents are
    in the closure. Qualitative determinism is supplied by the caller.
    """
    functional_set = _functional_vertices(graph, functional)
    known = set(normalize_seeds(node_positions(graph.topology.nodes), conditioned))
    parents: dict[str, set[str]] = {v: set() for v in functional_set}
    for source, target in graph.topology.directed:
        if target in parents:
            parents[target].add(source)
    for vertex in _topological_order(graph.topology):
        if vertex in parents and parents[vertex] <= known:
            known.add(vertex)
    return frozenset(known)


def functional_latent_projection(
    graph: DAG,
    observed: str | Iterable[str],
    functional: str | Iterable[str],
) -> AcyclicDirectedBidirectedGraph:
    """Apply Chen–Darwiche (2024), Definitions 9 and 12.

    Each hidden functional vertex is removed after connecting each of its
    parents to each of its children. The remaining latent variables are
    marginalized by ordinary latent projection.
    """
    functional_set = _functional_vertices(graph, functional)
    nodes = graph.topology.nodes
    observed_set = normalize_seeds(node_positions(nodes), observed)
    if functional_set & observed_set:
        raise IdentificationDomainError("functional projection requires all functional vertices to be hidden")

    edges = set(graph.topology.directed)
    for vertex in nodes:
        if vertex in functional_set:
            parents = {source for source, target in edges if target == vertex}
            children = {target for source, target in edges if source == vertex}
            edges = {(source, target) for source, target in edges if vertex not in (source, target)}
            edges.update((parent, child) for parent in parents for child in children)
    reduced = DAG.from_graph(DirectedBidirectedGraph(
        nodes=(v for v in nodes if v not in functional_set), directed=edges,
    ))
    return latent_projection(reduced, observed_set)


def identify_effect_with_hidden_functional_variables(
    graph: DAG,
    *,
    observed: str | Iterable[str],
    functional: str | Iterable[str],
    outcomes: str | Iterable[str],
    interventions: str | Iterable[str] = (),
) -> IdentificationResult:
    """Run ordinary ID after functional projection, as in Chen–Darwiche (2024), Corollary 14.

    The interpretation assumes strict positivity of the joint observed law
    and that all supplied functional vertices are hidden and deterministic
    given their parents. Returned graph witnesses refer to the projection.
    """
    projected = functional_latent_projection(graph, observed, functional)
    return identify_causal_effect(projected, outcomes=outcomes, interventions=interventions)
