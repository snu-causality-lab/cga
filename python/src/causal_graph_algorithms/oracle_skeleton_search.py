"""Small oracle searches for skeletons, changing modules and Possible-D-SEP."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations
from types import MappingProxyType
from typing import TypeAlias

from ._validation import node_positions, normalize_nodes, require_vertex
from .conditional_independence import CIDomainError, CIOracle, CIStatement
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .pc_stable import PCStableSkeleton
from .separator_search import SearchBudgetExceeded


_Pair: TypeAlias = tuple[str, str]
_Separator: TypeAlias = tuple[str, ...]


def _budget(limit: int, parameter: str) -> Callable[[], None]:
    if type(limit) is not int or limit < 0:
        raise GraphValidationError(f"{parameter} must be a nonnegative integer")
    calls = 0

    def charge() -> None:
        nonlocal calls
        calls += 1
        if calls > limit:
            raise SearchBudgetExceeded(f"oracle search exceeded {parameter}={limit}")

    return charge


def _ordered_nodes(nodes: Iterable[str]) -> tuple[str, ...]:
    if isinstance(nodes, (str, bytes, set, frozenset)):
        raise CIDomainError("nodes must be an ordered iterable of labels")
    return normalize_nodes(nodes)


def _test_oracle(oracle: CIOracle, limit: int) -> Callable[[str, str, _Separator], bool]:
    if not callable(oracle):
        raise CIDomainError("a callable CI oracle is required")
    charge = _budget(limit, "max_queries")

    def evaluate(left: str, right: str, given: _Separator) -> bool:
        charge()
        answer = oracle(CIStatement(left, right, given))
        if type(answer) is not bool:
            raise CIDomainError("a CI oracle must return bool for every tested statement")
        return answer

    return evaluate


def _conditioning_sets(
    pools: tuple[_Separator, ...], max_size: int,
) -> Iterator[_Separator]:
    seen: set[_Separator] = set()
    for size in range(min(max_size, max(map(len, pools))) + 1):
        for pool in pools:
            for given in combinations(pool, size):
                if given not in seen:
                    seen.add(given)
                    yield given


def _line_graph(nodes: tuple[str, ...], edges: Iterable[_Pair]) -> EndpointMarkedGraph:
    return EndpointMarkedGraph(nodes=nodes, edges=((a, Mark.TAIL, b, Mark.TAIL) for a, b in edges))


def reduced_pc_oracle_skeleton(
    nodes: Iterable[str], oracle: CIOracle, *, max_conditioning_size: int,
    max_queries: int = 100_000,
) -> PCStableSkeleton:
    """Apply the global conditioning cap of rPC-full with a fixed CI oracle.

    Sondhi–Shojaie (2019), Algorithm 1 searches all subsets of the other
    vertices of size at most eta. Here the supplied oracle makes each
    deletion decision. The result records the first separating set found.
    """
    labels = _ordered_nodes(nodes)
    if type(max_conditioning_size) is not int or max_conditioning_size < 0:
        raise GraphValidationError("max_conditioning_size must be a nonnegative integer")
    test = _test_oracle(oracle, max_queries)
    edges = []
    separators = {}
    for a, b in combinations(labels, 2):
        pair = frozenset((a, b))
        pool = tuple(vertex for vertex in labels if vertex not in pair)
        for given in _conditioning_sets((pool,), max_conditioning_size):
            if test(a, b, given):
                separators[pair] = given
                break
        else:
            edges.append((a, b))
    return PCStableSkeleton(_line_graph(labels, edges), separators)


@dataclass(frozen=True, slots=True)
class CDNoDSkeleton:
    graph: EndpointMarkedGraph
    changing: tuple[str, ...]
    separating_sets: Mapping[frozenset[str], _Separator]


def cdnod_oracle_skeleton(
    system: Iterable[str], context: str, oracle: CIOracle, *, max_queries: int = 100_000,
) -> CDNoDSkeleton:
    """Run the two skeleton searches of Huang et al. (2020), Algorithm 1.

    The context is a surrogate index for changing mechanisms. Its incident
    lines report variables whose module changes under the paper's assumptions.
    Conditional independence decisions are supplied by the caller.
    """
    nodes = _ordered_nodes(system)
    labels = normalize_nodes((*nodes, context))
    test = _test_oracle(oracle, max_queries)
    edges = []
    changing = []
    separators = {}
    for vertex in nodes:
        pool = tuple(other for other in nodes if other != vertex)
        for given in _conditioning_sets((pool,), len(pool)):
            if test(vertex, context, given):
                separators[frozenset((vertex, context))] = given
                break
        else:
            edges.append((vertex, context))
            changing.append(vertex)
    for a, b in combinations(nodes, 2):
        pair = frozenset((a, b))
        pool = tuple(other for other in labels if other not in pair)
        for given in _conditioning_sets((pool,), len(pool)):
            if test(a, b, given):
                separators[pair] = given
                break
        else:
            edges.append((a, b))
    return CDNoDSkeleton(_line_graph(labels, edges), tuple(changing), MappingProxyType(separators))


def _check_pds_graph(graph: EndpointMarkedGraph) -> None:
    if not isinstance(graph, EndpointMarkedGraph) or any(
        Mark.TAIL in (am, bm) for _, am, _, bm in graph.edges
    ):
        raise GraphValidationError("Possible-D-SEP requires a circle-and-arrow endpoint graph")


def _pds_from(
    graph: EndpointMarkedGraph, source: str, charge: Callable[[], None],
) -> tuple[str, ...]:
    adjacent: dict[str, set[str]] = {vertex: set() for vertex in graph.nodes}
    arrows: set[_Pair] = set()
    for a, am, b, bm in graph.edges:
        adjacent[a].add(b)
        adjacent[b].add(a)
        if am is Mark.ARROW:
            arrows.add((b, a))
        if bm is Mark.ARROW:
            arrows.add((a, b))
    positions = node_positions(graph.nodes)
    neighbors = {v: tuple(sorted(row, key=positions.__getitem__)) for v, row in adjacent.items()}
    reached = {source}
    pending: list[tuple[str, ...]] = [(source,)]
    while pending and len(reached) < len(graph.nodes):
        charge()
        path = pending.pop()
        middle = path[-1]
        reached.add(middle)
        for right in reversed(neighbors[middle]):
            if right in path:
                continue
            if len(path) >= 2:
                left = path[-2]
                collider = (left, middle) in arrows and (right, middle) in arrows
                if not collider and right not in adjacent[left]:
                    continue
            pending.append((*path, right))
    return tuple(vertex for vertex in graph.nodes if vertex in reached and vertex != source)


def possible_dsep_candidates(
    graph: EndpointMarkedGraph, source: str, *, max_states: int = 100_000,
) -> tuple[str, ...]:
    """List vertices reached through collider-or-triangle simple paths.

    Uses the Possible-D-SEP definition of Colombo et al. (2012), Definition
    3.3. The starting vertex is omitted. Paths are explored within a bound.
    """
    _check_pds_graph(graph)
    require_vertex(node_positions(graph.nodes), source)
    return _pds_from(graph, source, _budget(max_states, "max_states"))


def refine_skeleton_with_possible_dsep(
    graph: EndpointMarkedGraph, oracle: CIOracle, *, max_path_states: int = 100_000,
    max_queries: int = 100_000,
) -> PCStableSkeleton:
    """Run the FCI Possible-D-SEP deletion stage on a collider-marked graph.

    Use an input carrying the initial skeleton and collider marks. Candidate
    sets are fixed from that input. For each link, test subsets from each
    endpoint's set separately, omitting both query endpoints. The returned
    undirected skeleton and sepsets cover this deletion stage only.
    """
    _check_pds_graph(graph)
    test = _test_oracle(oracle, max_queries)
    charge = _budget(max_path_states, "max_path_states")
    pds = {v: _pds_from(graph, v, charge) for v in graph.nodes}
    edges = []
    separators = {}
    positions = node_positions(graph.nodes)
    pairs = sorted(((a, b) for a, _, b, _ in graph.edges), key=lambda p: (positions[p[0]], positions[p[1]]))
    for a, b in pairs:
        pair = frozenset((a, b))
        pools = tuple(tuple(v for v in pds[x] if v not in pair) for x in (a, b))
        for given in _conditioning_sets(pools, len(graph.nodes)):
            if test(a, b, given):
                separators[pair] = given
                break
        else:
            edges.append((a, b))
    return PCStableSkeleton(_line_graph(graph.nodes, edges), separators)
