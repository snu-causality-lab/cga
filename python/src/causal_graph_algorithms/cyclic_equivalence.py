"""Claassen–Mooij cyclic equivalence, corrected in arXiv:2309.03092v1."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .directed_bidirected import DAG, DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .intervention_structure_algorithms import cyclic_markov_graph

_Triple = tuple[str, str, str]
_Pair = tuple[str, str]
_Marks = tuple[Mark, Mark]
_ARROW = (Mark.TAIL, Mark.ARROW)
_REVERSE_ARROW = (Mark.ARROW, Mark.TAIL)
_UNDIRECTED = (Mark.TAIL, Mark.TAIL)
_CIRCLES = (Mark.CIRCLE, Mark.CIRCLE)


def _triple(left: str, middle: str, right: str) -> _Triple:
    return (left, middle, right) if left < right else (right, middle, left)


def _reachable(seed: str, neighbors: dict[str, set[str]], retained: set[str]) -> set[str]:
    reached = {seed}
    pending = [seed]
    while pending:
        for vertex in (neighbors[pending.pop()] & retained) - reached:
            reached.add(vertex)
            pending.append(vertex)
    return reached


@dataclass(frozen=True, slots=True)
class CyclicPartialAncestralGraph:
    """Algorithm 2's endpoint topology and its dashed-underlined triples.

    A tail represents ancestry, including mutual ancestry for undirected
    edges. Circles include any marks left open by Algorithm 2.
    """

    topology: EndpointMarkedGraph
    virtual_v_structures: tuple[_Triple, ...]


class _CMAGPatterns:
    """CMAG patterns used by the corrected Theorem 1 and Algorithm 2."""

    def __init__(self, graph: DAG | DirectedBidirectedGraph) -> None:
        cmag = cyclic_markov_graph(graph)
        nodes = cmag.topology.nodes
        self.topology = cmag.topology
        self.underlined = frozenset(_triple(*triple) for triple in cmag.virtual_v_structures)
        self.marks: dict[_Pair, _Marks] = {}
        self.neighbors: dict[str, set[str]] = {v: set() for v in nodes}
        self.parents: dict[str, set[str]] = {v: set() for v in nodes}
        self.undirected: dict[str, set[str]] = {v: set() for v in nodes}
        self.tails: dict[str, set[str]] = {v: set() for v in nodes}
        for left, a, right, b in cmag.topology.edges:
            self.marks[left, right] = (a, b)
            self.marks[right, left] = (b, a)
            self.neighbors[left].add(right)
            self.neighbors[right].add(left)
            if (a, b) == _ARROW:
                self.parents[right].add(left)
            elif (a, b) == _REVERSE_ARROW:
                self.parents[left].add(right)
            else:
                self.undirected[left].add(right)
                self.undirected[right].add(left)
            if a is Mark.TAIL:
                self.tails[left].add(right)
            if b is Mark.TAIL:
                self.tails[right].add(left)

        self.skeleton = frozenset(frozenset(pair) for pair in self.marks)
        self.colliders = frozenset(
            _triple(left, middle, right)
            for middle in nodes
            for left, right in combinations(self.parents[middle], 2)
            if right not in self.neighbors[left]
        )
        self.v_structures = self.colliders - self.underlined
        universe = set(nodes)
        self.descendants = {v: _reachable(v, self.tails, universe) for v in nodes}

        virtual_colliders = set(self.underlined)
        u_entries: set[_Pair] = set()
        for middle in nodes:
            if not self.undirected[middle]:
                continue
            for source in self.parents[middle]:
                # Lemma 2. Stop at an exit parent, keeping only internal
                # vertices that can belong to an uncovered path from source.
                retained = (universe - self.neighbors[source]) | {middle}
                reached = _reachable(middle, self.undirected, retained)
                exit_parents = {
                    parent for vertex in reached - {middle} for parent in self.parents[vertex]
                } - (self.neighbors[source] | self.neighbors[middle] | {source})
                if exit_parents:
                    u_entries.add((source, middle))
                virtual_colliders.update(_triple(source, middle, other) for other in exit_parents)
        self.virtual_colliders = frozenset(virtual_colliders)
        self.u_entries = frozenset(u_entries)

    def ancestry_signature(self) -> frozenset[tuple[_Triple, _Triple]]:
        return frozenset(
            (virtual, underlined)
            for virtual in self.virtual_colliders
            for underlined in self.underlined
            if (virtual[0], virtual[2]) == (underlined[0], underlined[2])
            and underlined[1] in self.descendants[virtual[1]]
        )


def cyclic_markov_equivalent(
    left: DAG | DirectedBidirectedGraph,
    right: DAG | DirectedBidirectedGraph,
) -> bool:
    """Compare labelled directed graphs by the corrected cyclic equivalence theorem.

    Both inputs permit directed cycles and require purely directed edges.
    The theorem compares the d-separation models on the same vertex labels.
    """
    a = _CMAGPatterns(left)
    b = _CMAGPatterns(right)
    return (
        set(a.topology.nodes) == set(b.topology.nodes)
        and a.skeleton == b.skeleton
        and a.v_structures == b.v_structures
        and a.virtual_colliders == b.virtual_colliders
        and a.ancestry_signature() == b.ancestry_signature()
    )


def cyclic_partial_ancestral_graph(
    graph: DAG | DirectedBidirectedGraph,
) -> CyclicPartialAncestralGraph:
    """Construct the d-separation-complete CPAG of corrected Algorithm 2."""
    patterns = _CMAGPatterns(graph)
    nodes = patterns.topology.nodes
    marks = {pair: _CIRCLES for pair in patterns.marks}

    def orient(source: str, target: str) -> None:
        marks[source, target] = patterns.marks[source, target]
        marks[target, source] = patterns.marks[target, source]

    for left, middle, right in patterns.colliders:
        orient(left, middle)
        orient(right, middle)
    for source, middle in patterns.u_entries:
        orient(source, middle)

    for left, middle, right in patterns.underlined:
        for neighbor in patterns.neighbors[middle]:
            if marks[middle, neighbor] != _CIRCLES:
                continue
            if (left, neighbor, right) in patterns.virtual_colliders:
                orient(middle, neighbor)
                continue
            if patterns.marks[middle, neighbor] != _ARROW:
                continue
            if any(
                (left, parent, right) in patterns.v_structures
                and neighbor in patterns.descendants[parent]
                for parent in nodes
            ):
                continue

            # A shortest ancestral path to neighbor avoids chords to middle.
            retained = (set(nodes) - patterns.neighbors[middle] - {middle}) | {neighbor}
            if any(
                other in retained
                and middle not in patterns.descendants[other]
                and neighbor in _reachable(other, patterns.tails, retained)
                for other in nodes
                if (left, other, right) in patterns.virtual_colliders
            ):
                orient(middle, neighbor)

    topology = EndpointMarkedGraph(
        nodes=nodes,
        edges=(
            (left, a, right, b)
            for left, right in combinations(nodes, 2)
            if (pair := (left, right)) in marks
            for a, b in (marks[pair],)
        ),
    )
    positions = {v: i for i, v in enumerate(nodes)}
    triples = [
        (left, middle, right) if positions[left] < positions[right] else (right, middle, left)
        for left, middle, right in patterns.underlined
    ]
    return CyclicPartialAncestralGraph(
        topology, tuple(sorted(triples, key=lambda t: (positions[t[1]], positions[t[0]], positions[t[2]]))),
    )
