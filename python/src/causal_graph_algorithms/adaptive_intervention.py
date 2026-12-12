"""Clique separators for adaptive perfect-intervention design."""

from __future__ import annotations

from .active_design import PerfectInterventionState
from .chordal import _maximal_clique_tree
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .pdag import CPDAG, PDAG


def undirected_chain_components(graph: PDAG | CPDAG) -> tuple[EndpointMarkedGraph, ...]:
    """Return the connected components containing undirected edges."""
    if not isinstance(graph, (PDAG, CPDAG)):
        raise GraphValidationError("chain components require a PDAG or CPDAG")
    topology = graph.topology
    lines = tuple(edge for edge in topology.edges if edge[1] is edge[3] is Mark.TAIL)
    neighbors: dict[str, set[str]] = {node: set() for node in topology.nodes}
    for a, _, b, _ in lines:
        neighbors[a].add(b)
        neighbors[b].add(a)
    remaining = {node for node, adjacent in neighbors.items() if adjacent}
    components = []
    for start in topology.nodes:
        if start not in remaining:
            continue
        remaining.remove(start)
        members = {start}
        stack = [start]
        while stack:
            reached = neighbors[stack.pop()] & remaining
            remaining.difference_update(reached)
            members.update(reached)
            stack.extend(reached)
        components.append(EndpointMarkedGraph(
            nodes=(node for node in topology.nodes if node in members),
            edges=(edge for edge in lines if edge[0] in members),
        ))
    return tuple(components)


def balanced_clique_separator(graph: EndpointMarkedGraph) -> tuple[str, ...]:
    """Find a clique whose deletion leaves components of at most half the size."""
    cliques, tree = _maximal_clique_tree(graph)
    if not cliques or any(not cliques[child] & cliques[parent] for child, parent in tree):
        raise GraphValidationError("balanced clique separator requires a nonempty connected graph")
    sizes = [len(clique) for clique in cliques]
    children: list[list[int]] = [[] for _ in cliques]
    for child, parent in tree:
        children[parent].append(child)
        # Shared vertices are counted at their first clique in the rooted tree.
        sizes[child] -= len(cliques[child] & cliques[parent])
    for child, parent in reversed(tree):
        sizes[parent] += sizes[child]
    half = len(graph.nodes) // 2
    centroid = next(
        i for i in range(len(cliques)) if len(graph.nodes) - sizes[i] <= half
        and all(sizes[child] <= half for child in children[i])
    )
    return tuple(node for node in graph.nodes if node in cliques[centroid])


def choose_clique_separator_interventions(state: PerfectInterventionState) -> tuple[str, ...]:
    """Propose separate singleton experiments on balanced clique separators.

    This is the batch selection step of the unweighted adaptive search of
    Choo, Shiragur, and Bhattacharyya (2022). Update the state with observed
    outcomes before selecting another batch.
    """
    if not isinstance(state, PerfectInterventionState):
        raise GraphValidationError("separator search requires a perfect intervention state")
    chosen = {
        node for component in undirected_chain_components(state.essential_graph)
        for node in balanced_clique_separator(component)
    }
    return tuple(node for node in state.nodes if node in chosen)


def _clique_tree_partition(
    graph: EndpointMarkedGraph, separators: int,
) -> set[str]:
    cliques, tree = _maximal_clique_tree(graph)
    if len(cliques) == 1:
        return set(cliques[0])
    cap = (len(cliques) + separators) // (separators + 1)
    counts = [1] * len(cliques)
    selected: set[str] = set()
    for child, parent in reversed(tree):
        if counts[child] > cap:
            selected.update(cliques[child])
        else:
            counts[parent] += counts[child]
    if counts[0] > cap:
        selected.update(cliques[0])
    return selected


def choose_r_adaptive_interventions(
    state: PerfectInterventionState, *, rounds: int, round_index: int = 0,
) -> tuple[str, ...]:
    """Choose the singleton experiments for one round of Choo–Shiragur (2023).

    The index starts at zero. Submit the batch together, update the state
    with its outcomes and then advance the round. A component that is
    already a clique is covered in its current round. The last round
    targets every remaining vertex incident to an undirected line.
    """
    if not isinstance(state, PerfectInterventionState):
        raise GraphValidationError("round design requires a perfect intervention state")
    if (type(rounds) is not int or rounds < 1 or type(round_index) is not int
            or not 0 <= round_index < rounds):
        raise GraphValidationError("round_index must be in [0, rounds) with positive rounds")
    components = undirected_chain_components(state.essential_graph)
    if not components:
        return ()
    n = len(state.nodes)
    effective_rounds = min(rounds, (n - 1).bit_length())
    if round_index >= effective_rounds - 1:
        selected = {node for component in components for node in component.nodes}
    else:
        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            if mid**effective_rounds < n:
                lo = mid + 1
            else:
                hi = mid
        selected = {node for component in components for node in _clique_tree_partition(component, lo)}
    return tuple(node for node in state.nodes if node in selected)
