"""Clique-Picking count and exact uniform sampling of DAGs from a CPDAG."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import factorial, prod
from random import Random, SystemRandom

from .chordal import chordal_elimination_forest
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .pdag import CPDAG, PDAGDomainError

_Vertices = frozenset[str]


def _prefix_count(size: int, forbidden_sizes: Iterable[int]) -> int:
    """Count permutations avoiding a chain of unordered forbidden prefixes."""
    counts: dict[int, int] = {}
    for count in (*sorted(set(forbidden_sizes)), size):
        if count in counts:
            return 0  # The whole remaining set is forbidden.
        counts[count] = factorial(count) - sum(
            previous * factorial(count - prefix)
            for prefix, previous in counts.items()
        )
    return counts[size]


@dataclass(frozen=True)
class _Clique:
    vertices: _Vertices
    forbidden: tuple[_Vertices, ...]
    components: tuple[_Vertices, ...]


class _CliquePicking:
    def __init__(self, graph: CPDAG) -> None:
        if not isinstance(graph, CPDAG):
            raise PDAGDomainError("Clique-Picking requires a validated CPDAG")
        self.nodes = graph.topology.nodes
        self.position = {v: i for i, v in enumerate(self.nodes)}
        self.neighbors: dict[str, set[str]] = {v: set() for v in self.nodes}
        self.fixed = []
        for a, am, b, bm in graph.topology.edges:
            if am is bm is Mark.TAIL:
                self.neighbors[a].add(b)
                self.neighbors[b].add(a)
            else:
                self.fixed.append((a, b) if am is Mark.TAIL else (b, a))
        self.components = self._components(frozenset(self.nodes))
        self.weights: dict[_Vertices, tuple[tuple[_Clique, int], ...]] = {}
        self.counts: dict[_Vertices, int] = {}

    def _components(self, vertices: _Vertices) -> tuple[_Vertices, ...]:
        remaining = set(vertices)
        components = []
        for start in sorted(vertices, key=self.position.__getitem__):
            if start not in remaining:
                continue
            remaining.remove(start)
            members = {start}
            pending = [start]
            while pending:
                reached = self.neighbors[pending.pop()] & remaining
                remaining.difference_update(reached)
                members.update(reached)
                pending.extend(reached)
            components.append(frozenset(members))
        return tuple(components)

    def _after(self, vertices: _Vertices, clique: _Vertices) -> tuple[_Vertices, ...]:
        # Algorithm 4 with maximum-cardinality labels.
        labels = dict.fromkeys(vertices - clique, 0)
        for v in clique:
            for neighbor in self.neighbors[v] & labels.keys():
                labels[neighbor] += 1
        processed: set[str] = set()
        groups: list[_Vertices] = []
        while labels:
            maximum = max(labels.values())
            tied = frozenset(v for v, score in labels.items() if score == maximum)
            groups.extend(self._components(tied - processed))
            processed.update(tied)
            chosen = min(tied, key=self.position.__getitem__)
            del labels[chosen]
            for neighbor in self.neighbors[chosen] & labels.keys():
                labels[neighbor] += 1
        return tuple(groups)

    def _cliques(self, vertices: _Vertices) -> tuple[_Clique, ...]:
        nodes = sorted(vertices, key=self.position.__getitem__)
        induced = EndpointMarkedGraph(
            nodes=nodes,
            edges=(
                (v, Mark.TAIL, w, Mark.TAIL)
                for v in nodes for w in self.neighbors[v] & vertices
                if self.position[v] < self.position[w]
            ),
        )
        bags = tuple(dict.fromkeys(
            frozenset(bag.members) for bag in chordal_elimination_forest(induced).bags
        ))
        maximal = tuple(bag for bag in bags if not any(bag < other for other in bags))

        # A maximum-intersection spanning tree is a clique tree. Keep the
        # separators on each root path for the forbidden-prefix recurrence.
        paths: dict[int, tuple[_Vertices, ...]] = {0: ()}
        links = {i: (0, maximal[0] & maximal[i]) for i in range(1, len(maximal))}
        while links:
            index = max(links, key=lambda i: len(links[i][1]))
            parent, separator = links.pop(index)
            paths[index] = (*paths[parent], separator)
            for other, (_, best) in links.items():
                connection = maximal[index] & maximal[other]
                if len(connection) > len(best):
                    links[other] = (index, connection)
        return tuple(
            _Clique(clique, tuple(dict.fromkeys(s for s in paths[i] if s <= clique)),
                    self._after(vertices, clique))
            for i, clique in enumerate(maximal)
        )

    def count(self) -> int:
        pending: list[tuple[_Vertices, tuple[_Clique, ...] | None]] = [
            (component, None) for component in self.components
        ]
        while pending:
            vertices, cliques = pending.pop()
            if vertices in self.counts:
                continue
            if cliques is None:
                cliques = self._cliques(vertices)
                pending.append((vertices, cliques))
                pending.extend(
                    (component, None) for clique in cliques for component in clique.components
                    if component not in self.counts
                )
                continue
            self.weights[vertices] = tuple(
                (clique, _prefix_count(len(clique.vertices), map(len, clique.forbidden))
                 * prod(self.counts[component] for component in clique.components))
                for clique in cliques
            )
            self.counts[vertices] = sum(weight for _, weight in self.weights[vertices])
        return prod(self.counts[component] for component in self.components)

    def _permutation(self, clique: _Clique, rank: int) -> tuple[str, ...]:
        remaining = sorted(clique.vertices, key=self.position.__getitem__)
        forbidden = clique.forbidden
        order = []
        while remaining:
            for vertex in remaining:
                active = tuple(prefix - {vertex} for prefix in forbidden if vertex in prefix)
                width = _prefix_count(len(remaining) - 1, map(len, active))
                if rank < width:
                    forbidden = active
                    order.append(vertex)
                    remaining.remove(vertex)
                    break
                rank -= width
            else:
                raise RuntimeError("Clique-Picking permutation rank is out of range")
        return tuple(order)

    def dag(self, rank: int) -> DAG:
        pending: list[tuple[_Vertices, int]] = []
        for component in self.components:
            rank, digit = divmod(rank, self.counts[component])
            pending.append((component, digit))
        order: list[str] = []
        pending.reverse()
        while pending:
            component, digit = pending.pop()
            for clique, width in self.weights[component]:
                if digit < width:
                    break
                digit -= width
            else:
                raise RuntimeError("Clique-Picking component rank is out of range")
            children = []
            for child in clique.components:
                digit, child_rank = divmod(digit, self.counts[child])
                children.append((child, child_rank))
            order.extend(self._permutation(clique, digit))
            pending.extend(reversed(children))
        position = {v: i for i, v in enumerate(order)}
        edges = [(v, w) for v in self.nodes for w in self.neighbors[v]
                 if position[v] < position[w]]
        return DAG.from_graph(DirectedBidirectedGraph(nodes=self.nodes, directed=(*self.fixed, *edges)))


def count_cpdag_dags(graph: CPDAG) -> int:
    """Return the exact size of the observational DAG equivalence class."""
    return _CliquePicking(graph).count()


def sample_cpdag_dag(graph: CPDAG, *, rng: Random | None = None) -> DAG:
    """Draw a uniform representative using one integer draw over exact ranks."""
    if rng is not None and not isinstance(rng, Random):
        raise PDAGDomainError("rng must be a random.Random instance")
    plan = _CliquePicking(graph)
    total = plan.count()
    return plan.dag((rng if rng is not None else SystemRandom()).randrange(total))
