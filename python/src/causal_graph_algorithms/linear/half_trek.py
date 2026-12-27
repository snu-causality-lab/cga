"""Graphical identifiability tests for linear SEMs via the half-trek criterion."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TypeAlias

from ..directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from ..errors import IdentificationDomainError
from ..smucler_adjustment import _augmenting_path


@dataclass(frozen=True, slots=True)
class HalfTrek:
    """A source and its directed right side, ending at the assigned parent.

    The right side begins at the source or at one of its bidirected neighbors.
    It may consist of a single vertex.
    """

    source: str
    right_side: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HalfTrekIdentificationStep:
    """A right-disjoint half-trek system that identifies this vertex's coefficients."""

    vertex: str
    half_treks: tuple[HalfTrek, ...]


@dataclass(frozen=True, slots=True)
class HalfTrekIdentifiable:
    """The half-trek criterion certifies generic rational identifiability."""

    steps: tuple[HalfTrekIdentificationStep, ...]

    @property
    def order(self) -> tuple[str, ...]:
        return tuple(step.vertex for step in self.steps)


@dataclass(frozen=True, slots=True)
class HalfTrekFlowCut:
    """A minimum internal-vertex cut in the Theorem 8 network.

    `left_pairs` list unordered source/head pairs in graph order.
    `right_vertices` list ordered (head, vertex) pairs for the right-side copies.
    """

    left_pairs: tuple[tuple[str, str], ...]
    right_vertices: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class HalfTrekInfiniteToOne:
    """The global flow obstruction certifies a generically infinite-to-one map."""

    required_flow: int
    maximum_flow: int
    cut: HalfTrekFlowCut


@dataclass(frozen=True, slots=True)
class HalfTrekInconclusive:
    """Both criteria are inconclusive; the completed steps still certify their vertices."""

    steps: tuple[HalfTrekIdentificationStep, ...]
    unresolved: tuple[str, ...]
    maximum_flow: int


HalfTrekResult: TypeAlias = HalfTrekIdentifiable | HalfTrekInfiniteToOne | HalfTrekInconclusive


def _vertex_flow(
    graph: list[list[int]],
    entries: tuple[int, ...],
    exits: tuple[int, ...],
    *,
    extract_paths: bool,
) -> tuple[int, tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Integral unit-vertex flow, with paths for a complete local system or a cut."""
    source = 2 * len(graph)
    sink = source + 1
    capacities: list[dict[int, int]] = [{} for _ in range(sink + 1)]
    infinity = len(entries) + 1

    def arc(start: int, end: int, capacity: int) -> None:
        capacities[start][end] = capacity
        capacities[end].setdefault(start, 0)

    for vertex, neighbors in enumerate(graph):
        arc(2 * vertex, 2 * vertex + 1, 1)
        for neighbor in neighbors:
            arc(2 * vertex + 1, 2 * neighbor, infinity)
    for vertex in entries:
        arc(source, 2 * vertex, infinity)
    for vertex in exits:
        arc(2 * vertex + 1, sink, infinity)

    adjacency = tuple(tuple(row) for row in capacities)
    residual = [row.copy() for row in capacities]
    value = 0
    while (path := _augmenting_path(adjacency, residual, source, sink)) is not None:
        # Residual capacities are integral, so one unit is feasible along the path.
        for start, end in path:
            residual[start][end] -= 1
            residual[end][start] += 1
        value += 1

    if extract_paths:
        if value != len(exits):
            return value, (), ()
        remaining = [
            {end: max(0, capacity - residual[start][end]) for end, capacity in row.items()}
            for start, row in enumerate(capacities)
        ]
        paths: list[tuple[int, ...]] = []
        for _ in range(value):
            path = _augmenting_path(adjacency, remaining, source, sink)
            if path is None:
                raise RuntimeError("incomplete integral half-trek flow decomposition")
            paths.append(tuple(end // 2 for _, end in path if end < source and end % 2 == 0))
            for start, end in path:
                remaining[start][end] -= 1
        return value, tuple(paths), ()

    seen = {source}
    pending = [source]
    while pending:
        vertex = pending.pop()
        for neighbor, capacity in residual[vertex].items():
            if capacity > 0 and neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    cut = tuple(v for v in range(len(graph)) if 2 * v in seen and 2 * v + 1 not in seen)
    return value, (), cut


def _half_trek_system(
    nodes: tuple[str, ...],
    children: tuple[tuple[int, ...], ...],
    siblings: tuple[frozenset[int], ...],
    allowed: tuple[int, ...],
    parents: tuple[int, ...],
) -> tuple[HalfTrek, ...] | None:
    """Theorem 6's local network, with one right-side copy of the graph."""
    left_size = len(allowed)
    adjacency = [
        [left_size + source, *(left_size + other for other in sorted(siblings[source]))]
        for source in allowed
    ]
    adjacency.extend([left_size + child for child in row] for row in children)
    count, paths, _ = _vertex_flow(
        adjacency, tuple(range(left_size)), tuple(left_size + parent for parent in parents),
        extract_paths=True,
    )
    if count != len(parents):
        return None
    return tuple(
        HalfTrek(nodes[allowed[path[0]]], tuple(nodes[vertex - left_size] for vertex in path[1:]))
        for path in sorted(paths, key=lambda accepted: accepted[-1])
    )


def _global_flow(
    nodes: tuple[str, ...],
    children: tuple[tuple[int, ...], ...],
    siblings: tuple[frozenset[int], ...],
    parents: tuple[tuple[int, ...], ...],
) -> tuple[int, HalfTrekFlowCut]:
    """Theorem 8's network, sharing one unit-capacity node per unordered pair."""
    n = len(nodes)
    heads = tuple(v for v in range(n) if parents[v])
    head_index = {head: i for i, head in enumerate(heads)}
    left_pairs = [
        (v, w) for v, w in combinations(range(n), 2)
        if w not in siblings[v] and (v in head_index or w in head_index)
    ]
    left_size = len(left_pairs)
    offset = {head: left_size + n * index for head, index in head_index.items()}
    adjacency: list[list[int]] = []
    for v, w in left_pairs:
        neighbors: list[int] = []
        for head, source in ((v, w), (w, v)):
            if head in offset:
                neighbors.append(offset[head] + source)
                neighbors.extend(offset[head] + sib for sib in sorted(siblings[source]))
        adjacency.append(neighbors)
    for head in heads:
        adjacency.extend([offset[head] + child for child in row] for row in children)
    exits = tuple(offset[head] + parent for head in heads for parent in parents[head])
    count, _, cut = _vertex_flow(adjacency, tuple(range(left_size)), exits, extract_paths=False)
    return count, HalfTrekFlowCut(
        left_pairs=tuple((nodes[left_pairs[v][0]], nodes[left_pairs[v][1]]) for v in cut if v < left_size),
        right_vertices=tuple(
            (nodes[heads[(v - left_size) // n]], nodes[(v - left_size) % n])
            for v in cut if v >= left_size
        ),
    )


def classify_half_trek(
    graph: DirectedBidirectedGraph | AcyclicDirectedBidirectedGraph | DAG,
) -> HalfTrekResult:
    """Apply Foygel, Draisma and Drton (2012), Algorithm 1 and Theorem 8.

    The directed-bidirected graph represents a linear SEM with free supported
    coefficients, invertible I minus the directed coefficient matrix, and a
    positive-definite error covariance supported on the bidirected edges.
    Directed cycles and bows are allowed. The three results concern generic
    identifiability in this covariance model.
    """
    if isinstance(graph, (DAG, AcyclicDirectedBidirectedGraph)):
        graph = graph.topology
    if not isinstance(graph, DirectedBidirectedGraph):
        raise IdentificationDomainError("half-trek requires a directed-bidirected graph")
    nodes = graph.nodes
    positions = {node: i for i, node in enumerate(nodes)}
    children = tuple(
        tuple(sorted(positions[w] for w in graph.directed_children(v))) for v in nodes
    )
    parents = tuple(
        tuple(sorted(positions[w] for w in graph.directed_parents(v))) for v in nodes
    )
    siblings = tuple(
        frozenset(positions[w] for w in graph.bidirected_neighbors(v)) for v in nodes
    )
    descendants = tuple(
        frozenset(positions[w] for w in graph.directed_descendants_reflexive(
            [node, *(nodes[sib] for sib in siblings[v])],
        )) - siblings[v] - {v}
        for v, node in enumerate(nodes)
    )

    solved = {v for v in range(len(nodes)) if not parents[v]}
    steps = [HalfTrekIdentificationStep(node, ()) for v, node in enumerate(nodes) if v in solved]
    while len(solved) < len(nodes):
        previous_count = len(solved)
        for v, node in enumerate(nodes):
            if v in solved:
                continue
            excluded = (descendants[v] - solved) | siblings[v] | {v}
            allowed = tuple(w for w in range(len(nodes)) if w not in excluded)
            if len(allowed) >= len(parents[v]):
                witness = _half_trek_system(nodes, children, siblings, allowed, parents[v])
                if witness is not None:
                    steps.append(HalfTrekIdentificationStep(node, witness))
                    solved.add(v)
        if len(solved) == previous_count:
            break

    if len(solved) == len(nodes):
        return HalfTrekIdentifiable(tuple(steps))
    required_flow = len(graph.directed)
    maximum_flow, cut = _global_flow(nodes, children, siblings, parents)
    if maximum_flow < required_flow:
        return HalfTrekInfiniteToOne(required_flow, maximum_flow, cut)
    return HalfTrekInconclusive(
        tuple(steps), tuple(node for v, node in enumerate(nodes) if v not in solved), maximum_flow,
    )
