"""Ordered triples and PAG construction from Claassen and Bucur (UAI 2022)."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations

from .endpoint_marked import EndpointMarkedGraph, Mark
from .equivalence import _TopologyIndex
from .errors import PAGDomainError
from .maximality import MaximalAncestralGraph
from .pag import _Conclusion, _OrientationConflict, _PAGState, _RULES, _directed, _saturate


@dataclass(frozen=True, slots=True)
class GPSOrderedTriple:
    """A collider or noncollider triple with its first discovery order."""

    left: str
    middle: str
    right: str
    order: int
    collider: bool


@dataclass(frozen=True, slots=True)
class GPSMarkovClass:
    """The skeleton, ordered triples and their implied core PAG."""

    skeleton: EndpointMarkedGraph
    ordered_triples: tuple[GPSOrderedTriple, ...]
    core_pag: EndpointMarkedGraph


def gps_markov_class(graph: MaximalAncestralGraph) -> GPSMarkovClass:
    """Build the ordered-triple representation in Definition 2 and Algorithm 1."""
    if not isinstance(graph, MaximalAncestralGraph):
        raise PAGDomainError("GPS ordered triples require a validated MAG")
    raw = graph.topology
    index = _TopologyIndex(raw)
    state = _PAGState.from_topology(
        EndpointMarkedGraph(nodes=raw.nodes, edges=(
            (a, Mark.CIRCLE, b, Mark.CIRCLE) for a, _, b, _ in raw.edges
        )),
        separators={},
    )
    skeleton = state.topology()
    triples: dict[tuple[str, str, str], GPSOrderedTriple] = {}
    pending: deque[GPSOrderedTriple] = deque()
    marks: set[_Conclusion] = set()

    def discover(a: str, b: str, c: str, order: int) -> None:
        if state.positions[a] > state.positions[c]:
            a, c = c, a
        if (a, b, c) in triples:
            return
        collider = (a, b, c) in index.colliders
        result = GPSOrderedTriple(a, b, c, order, collider)
        triples[a, b, c] = result
        pending.append(result)
        pending.append(GPSOrderedTriple(c, b, a, order, collider))

    for middle in raw.nodes:
        for a, c in combinations(state.ordered_neighbors(middle), 2):
            if not index.adjacent(a, c):
                discover(a, middle, c, 0)
                if (a, middle, c) in index.colliders:
                    marks.update(((middle, a, Mark.ARROW), (middle, c, Mark.ARROW)))

    colliders: dict[tuple[str, str], list[str]] = defaultdict(list)
    noncolliders: dict[tuple[str, str], list[str]] = defaultdict(list)
    while pending:
        triple = pending.popleft()
        prefix = (triple.left, triple.middle)
        if triple.collider:
            colliders[prefix].append(triple.right)
            complement = noncolliders[prefix]
        else:
            noncolliders[prefix].append(triple.right)
            complement = colliders[prefix]
        for other in complement:
            b, c = (triple.right, other) if triple.collider else (other, triple.right)
            if b == c or not index.adjacent(b, c):
                continue
            a = triple.middle
            discover(a, b, c, triple.order + 1)
            # c is the final endpoint of this derivation, even if the
            # reverse triple was already discovered through another prefix.
            mark = Mark.ARROW if (a, b, c) in index.colliders else Mark.TAIL
            marks.add((b, c, mark))

    try:
        state.apply("GPS-core", list(marks))
    except _OrientationConflict as error:
        raise PAGDomainError(str(error)) from error
    return GPSMarkovClass(skeleton, tuple(triples.values()), state.topology())


def _r4_prime(state: _PAGState) -> list[_Conclusion]:
    """Tail rule for a bidirected district among the known parents of y."""
    conclusions: list[_Conclusion] = []
    for y in state.nodes:
        parents = {z for z in state.ordered_neighbors(y) if _directed(state, z, y)}
        while parents:
            first = next(z for z in state.nodes if z in parents)
            parents.remove(first)
            pending = [first]
            district = [first]
            while pending:
                z = pending.pop()
                for other in state.ordered_neighbors(z):
                    if other in parents and (
                        state.mark(z, other), state.mark(other, z)
                    ) == (Mark.ARROW, Mark.ARROW):
                        parents.remove(other)
                        pending.append(other)
                        district.append(other)
            if any(state.mark(z, x) is Mark.ARROW and not state.adjacent(x, y)
                   for z in district for x in state.ordered_neighbors(z)):
                # The authors' executable R4c only refines unresolved
                # source endpoints and sets the corresponding head at y.
                for u in state.ordered_neighbors(y):
                    if state.mark(u, y) is Mark.CIRCLE and any(
                        state.mark(z, u) is Mark.ARROW for z in district
                    ):
                        conclusions.extend(((u, y, Mark.TAIL), (y, u, Mark.ARROW)))
    return conclusions


def gps_completed_pag(graph: MaximalAncestralGraph) -> EndpointMarkedGraph:
    """Complete the core PAG using Algorithm 2 and its district rule R4′.

    The input is a validated representative MAG. The output records the
    endpoint marks of its equivalence class.
    """
    core = gps_markov_class(graph).core_pag
    state = _PAGState.from_topology(core, separators={})
    try:
        _saturate(state, (*enumerate(_RULES[:3], 1), (4, _r4_prime)))
        return _saturate(state, enumerate(_RULES[4:], 5))
    except _OrientationConflict as error:
        raise PAGDomainError(str(error)) from error
