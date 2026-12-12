"""Directed clique graphs and residuals of moral DAGs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, groupby
from typing import TypeAlias

from .chordal import _maximal_clique_tree
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .endpoint_marked import Mark
from .errors import GraphValidationError
from .pdag import CPDAG

_CliqueEdge: TypeAlias = tuple[int, Mark, int, Mark]
_Clique: TypeAlias = frozenset[str]


@dataclass(frozen=True, slots=True)
class DirectedCliqueDecomposition:
    """A clique graph, one chosen tree, and its contracted residuals.

    Edges carry the two endpoint marks and index `cliques`. The contracted
    arrows index `contracted_cliques`, with a residual DAG for each component.
    """

    cliques: tuple[tuple[str, ...], ...]
    clique_graph_edges: tuple[_CliqueEdge, ...]
    tree_edges: tuple[_CliqueEdge, ...]
    contracted_cliques: tuple[tuple[int, ...], ...]
    contracted_arrows: tuple[tuple[int, int], ...]
    residuals: tuple[DAG, ...]


def _root(parents: list[int], vertex: int) -> int:
    while parents[vertex] != vertex:
        parents[vertex] = parents[parents[vertex]]
        vertex = parents[vertex]
    return vertex


def _orient_pair(
    a: int, b: int, cliques: tuple[_Clique, ...], arrows: frozenset[tuple[str, str]],
) -> _CliqueEdge:
    shared = cliques[a] & cliques[b]

    def mark(exclusive: _Clique) -> Mark:
        if any((w, v) in arrows for v in shared for w in exclusive):
            return Mark.TAIL
        if all((v, w) in arrows for v in shared for w in exclusive):
            return Mark.ARROW
        return Mark.CIRCLE

    a_mark, b_mark = mark(cliques[a] - shared), mark(cliques[b] - shared)
    if a_mark is b_mark is Mark.TAIL:
        raise RuntimeError("a moral DAG directed clique edge has no arrowhead")
    if a_mark is Mark.TAIL:
        b_mark = Mark.ARROW
    if b_mark is Mark.TAIL:
        a_mark = Mark.ARROW
    return a, a_mark, b, b_mark


def _clique_graph_pairs(cliques: tuple[_Clique, ...]) -> tuple[tuple[int, int], ...]:
    weighted = sorted(
        ((len(cliques[a] & cliques[b]), a, b) for a, b in combinations(range(len(cliques)), 2)),
        key=lambda pair: -pair[0],
    )
    forest = list(range(len(cliques)))
    edges = []
    for _, candidates in groupby(weighted, key=lambda pair: pair[0]):
        # A pair can belong to a maximum spanning tree exactly when its
        # endpoints are disconnected by all strictly higher-weight edges.
        tier = [(a, b) for _, a, b in candidates if _root(forest, a) != _root(forest, b)]
        for a, b in tier:
            edges.append((a, b))
            forest[_root(forest, b)] = _root(forest, a)
    return tuple(edges)


def _contracted_tree(
    size: int, edges: tuple[_CliqueEdge, ...],
) -> tuple[tuple[_CliqueEdge, ...], tuple[tuple[int, ...], ...], tuple[tuple[int, int], ...]]:
    forest = list(range(size))
    bidirected = list(range(size))
    incoming = [False] * size
    tree = []
    arrows = []
    for a, am, b, bm in edges:
        ra, rb = _root(forest, a), _root(forest, b)
        if ra == rb:
            continue
        ba, bb = _root(bidirected, a), _root(bidirected, b)
        # The no-conflicting-sources constraint survives every accepted edge.
        if am is bm is Mark.ARROW:
            if incoming[ba] and incoming[bb]:
                continue
            bidirected[bb] = ba
            incoming[ba] = incoming[ba] or incoming[bb]
        else:
            source, target = (a, b) if am is Mark.TAIL else (b, a)
            component = _root(bidirected, target)
            if incoming[component]:
                continue
            incoming[component] = True
            arrows.append((source, target))
        tree.append((a, am, b, bm))
        forest[rb] = ra
    if len(tree) != size - 1:
        raise RuntimeError("could not build a directed clique tree without conflicting sources")

    groups: dict[int, list[int]] = {}
    for index in range(size):
        groups.setdefault(_root(bidirected, index), []).append(index)
    components = tuple(tuple(group) for group in groups.values())
    output_index = {clique: i for i, group in enumerate(components) for clique in group}
    return tuple(tree), components, tuple((output_index[a], output_index[b]) for a, b in arrows)


def _residual_vertices(
    cliques: tuple[_Clique, ...], components: tuple[tuple[int, ...], ...],
    tree_arrows: tuple[tuple[int, int], ...],
) -> tuple[_Clique, ...]:
    bags = tuple(frozenset.union(*(cliques[i] for i in component)) for component in components)
    parents = {target: bags[source] for source, target in tree_arrows}
    return tuple(bag - parents.get(i, frozenset()) for i, bag in enumerate(bags))


def directed_clique_decomposition(graph: DAG) -> DirectedCliqueDecomposition:
    """Build a DCG, a tree-like CDCT, and residuals of a known moral DAG.

    Squires et al. (NeurIPS 2020), Definitions 1–6 and Lemma 2. The supplied
    DAG must have one undirected observational chain component. The returned
    decomposition can be used once the orientation data for the DCG are known.
    """
    if not isinstance(graph, DAG):
        raise GraphValidationError("a directed clique decomposition requires a validated DAG")
    observational = CPDAG.from_dag(graph).topology
    if not observational.nodes or any(
        am is not Mark.TAIL or bm is not Mark.TAIL for _, am, _, bm in observational.edges
    ):
        raise GraphValidationError("a directed clique decomposition requires a moral DAG")
    cliques, spanning = _maximal_clique_tree(observational)
    if any(not cliques[a] & cliques[b] for a, b in spanning):
        raise GraphValidationError("a directed clique decomposition requires one chain component")

    arrows = frozenset(graph.topology.directed)
    clique_edges = tuple(_orient_pair(a, b, cliques, arrows)
                         for a, b in _clique_graph_pairs(cliques))
    tree_edges, components, tree_arrows = _contracted_tree(len(cliques), clique_edges)
    residuals = []
    for vertices in _residual_vertices(cliques, components, tree_arrows):
        residuals.append(DAG.from_graph(DirectedBidirectedGraph(
            nodes=(v for v in observational.nodes if v in vertices),
            directed=((a, b) for a, b in graph.topology.directed if a in vertices and b in vertices),
        )))
    return DirectedCliqueDecomposition(
        tuple(tuple(v for v in observational.nodes if v in clique) for clique in cliques),
        clique_edges, tree_edges, components, tree_arrows, tuple(residuals),
    )
