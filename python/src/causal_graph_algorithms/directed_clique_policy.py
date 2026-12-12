"""Noiseless feedback for directed clique graphs."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import TypeAlias

from .active_design import PerfectInterventionState
from .adaptive_intervention import undirected_chain_components
from .ancestral import _directed_edges
from .chordal import _maximal_clique_tree
from .directed_bidirected import DAG
from .directed_clique_tree import (
    _Clique, _CliqueEdge, _clique_graph_pairs, _contracted_tree, _orient_pair,
    _residual_vertices, _root,
)
from .endpoint_marked import Mark
from .errors import GraphValidationError

_SingletonOracle: TypeAlias = Callable[[tuple[str]], Iterable[tuple[str, str]]]
_CliquePair: TypeAlias = tuple[int, int]


@dataclass(frozen=True, slots=True)
class PartiallyDirectedCliqueGraph:
    """Clique graph for one observational component with current endpoint marks."""

    cliques: tuple[tuple[str, ...], ...]
    edges: tuple[_CliqueEdge, ...]


def _current_edges(
    state: PerfectInterventionState, cliques: tuple[_Clique, ...], pairs: tuple[_CliquePair, ...],
) -> tuple[_CliqueEdge, ...]:
    arrows = frozenset(_directed_edges(state.essential_graph.topology))
    return tuple(_orient_pair(a, b, cliques, arrows) for a, b in pairs)


def orient_directed_clique_graph(
    state: PerfectInterventionState,
) -> tuple[PartiallyDirectedCliqueGraph, ...]:
    """Apply the published DCG endpoint test to currently agreed DAG edges.

    Each entry concerns a nontrivial observational chain component. A
    circle indicates an endpoint that the local test has yet to determine.
    """
    if not isinstance(state, PerfectInterventionState):
        raise GraphValidationError("clique orientation requires a perfect intervention state")
    result = []
    for component in undirected_chain_components(state.observational_graph):
        cliques, _ = _maximal_clique_tree(component)
        result.append(PartiallyDirectedCliqueGraph(
            tuple(tuple(v for v in component.nodes if v in clique) for clique in cliques),
            _current_edges(state, cliques, _clique_graph_pairs(cliques)),
        ))
    return tuple(result)


def _check_incomparable(cliques: tuple[_Clique, ...], pairs: tuple[_CliquePair, ...]) -> None:
    incident: list[list[_Clique]] = [[] for _ in cliques]
    for a, b in pairs:
        shared = cliques[a] & cliques[b]
        incident[a].append(shared)
        incident[b].append(shared)
    if any(left <= right or right <= left for labels in incident
           for left, right in combinations(labels, 2)):
        raise GraphValidationError("the clique policy requires intersection-incomparable cliques")


def _propagate_incomparable(
    size: int, edges: tuple[_CliqueEdge, ...],
) -> tuple[_CliqueEdge, ...]:
    incident: list[list[int]] = [[] for _ in range(size)]
    out = list(edges)
    pending = []
    for i, (a, am, b, bm) in enumerate(edges):
        incident[a].append(i)
        incident[b].append(i)
        if am is Mark.ARROW:
            pending.append((a, i))
        if bm is Mark.ARROW:
            pending.append((b, i))
    # Proposition 1 points all other intersection-incomparable edges
    # outward from a clique with an incoming arrowhead.
    while pending:
        clique, source = pending.pop()
        for index in incident[clique]:
            if index == source:
                continue
            a, am, b, bm = out[index]
            if Mark.CIRCLE not in (am, bm):
                continue
            left, right = (Mark.TAIL, Mark.ARROW) if clique == a else (Mark.ARROW, Mark.TAIL)
            if am not in (left, Mark.CIRCLE) or bm not in (right, Mark.CIRCLE):
                raise RuntimeError("incomparable clique directions conflict")
            out[index] = a, left, b, right
            pending.append((b if clique == a else a, index))
    return tuple(out)


def _unoriented_clique_center(size: int, edges: tuple[_CliqueEdge, ...]) -> int | None:
    # Clique graph edges are in decreasing separator size. Keep one maximum
    # weight tree per connected component of the unresolved edges.
    forest = list(range(size))
    adjacent: list[list[int]] = [[] for _ in range(size)]
    for a, am, b, bm in edges:
        ra, rb = _root(forest, a), _root(forest, b)
        if Mark.CIRCLE in (am, bm) and ra != rb:
            forest[rb] = ra
            adjacent[a].append(b)
            adjacent[b].append(a)
    start = next((i for i, neighbors in enumerate(adjacent) if neighbors), None)
    if start is None:
        return None
    parents = {start: start}
    nodes = [start]
    for node in nodes:
        for neighbor in adjacent[node]:
            if neighbor != parents[node]:
                parents[neighbor] = node
                nodes.append(neighbor)
    sizes = dict.fromkeys(nodes, 1)
    for node in reversed(nodes[1:]):
        sizes[parents[node]] += sizes[node]
    return min(
        node for node in nodes
        if len(nodes) - sizes[node] <= len(nodes) // 2
        and all(sizes[child] <= len(nodes) // 2 for child in adjacent[node] if child != parents[node])
    )


def _unoriented_vertices(state: PerfectInterventionState, vertices: _Clique) -> set[str]:
    return {v for a, am, b, bm in state.essential_graph.topology.edges
            if am is bm is Mark.TAIL and a in vertices and b in vertices for v in (a, b)}


@dataclass(frozen=True, slots=True)
class DirectedCliquePolicyResult:
    dag: DAG
    clique_interventions: tuple[tuple[str], ...]
    residual_interventions: tuple[tuple[str], ...]


def learn_dag_with_clique_policy(
    state: PerfectInterventionState, oracle: _SingletonOracle,
) -> DirectedCliquePolicyResult:
    """Run Squires et al.'s noiseless clique and residual phases on incomparable cliques.

    The oracle receives one target, encoded as a singleton tuple, and
    supplies the orientations of every edge crossing that intervention.
    Clique experiments use the trivial separate-singleton construction of
    Definition 8. The intervention count reflects that construction.
    """
    graphs = []
    for component in orient_directed_clique_graph(state):
        cliques = tuple(frozenset(clique) for clique in component.cliques)
        pairs = tuple((a, b) for a, _, b, _ in component.edges)
        _check_incomparable(cliques, pairs)
        graphs.append((cliques, pairs))
    clique_interventions: list[tuple[str]] = []
    residual_interventions: list[tuple[str]] = []

    def intervene(vertex: str, record: list[tuple[str]]) -> None:
        nonlocal state
        target = (vertex,)
        state = state.observe((target,), (oracle(target),))
        record.append(target)

    residuals: list[_Clique] = []
    vertices = frozenset(state.nodes)
    for cliques, pairs in graphs:
        while True:
            known = _propagate_incomparable(len(cliques), _current_edges(state, cliques, pairs))
            center = _unoriented_clique_center(len(cliques), known)
            if center is None:
                break
            previous_count = state.dag_count
            for vertex in state.nodes:
                if vertex in cliques[center] and vertex in _unoriented_vertices(
                    state, vertices,
                ):
                    intervene(vertex, clique_interventions)
            if state.dag_count == previous_count:
                raise RuntimeError("clique intervention did not resolve an outcome")
        _, components, arrows = _contracted_tree(len(cliques), known)
        residuals.extend(_residual_vertices(cliques, components, arrows))

    for residual in residuals:
        while uncertain := _unoriented_vertices(state, residual):
            vertex = next(v for v in state.nodes if v in uncertain)
            intervene(vertex, residual_interventions)

    if state.dag_count != 1:
        raise RuntimeError("clique and residual interventions left unresolved directions")
    return DirectedCliquePolicyResult(
        next(state.iter_compatible_dags()), tuple(clique_interventions), tuple(residual_interventions),
    )
