"""Finite ancestry-constraint and variable-removability checks."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations

from ._validation import node_positions, normalize_pair, require_vertex
from .conditional_independence import CIStatement
from .directed_bidirected import DAG
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .mag_listing import list_mag_equivalence_class
from .maximality import MaximalAncestralGraph
from .pag import ClosedPAG
from .separation import m_separated
from .separator_search import SearchBudgetExceeded
from .subgraph import induced_subgraph


@dataclass(frozen=True, slots=True)
class AncestryConstrainedMAGClass:
    """The number of compatible MAGs and their unanimous endpoint marks."""

    member_count: int
    consensus: EndpointMarkedGraph


def constrain_mag_ancestry(
    pag: ClosedPAG, *, required_paths: Iterable[tuple[str, str]] = (),
    forbidden_paths: Iterable[tuple[str, str]] = (), max_members: int = 10_000,
) -> AncestryConstrainedMAGClass | None:
    """Refine a MAG equivalence class with strict directed path constraints.

    Implements the finite completion specification of Borboudakis and
    Tsamardinos (2012) on directed mixed ancestral graphs without selection
    edges. A surviving mark is fixed when all compatible completions agree,
    and disputed marks are circles. The cap applies to the full MAG listing.
    """
    if not isinstance(pag, ClosedPAG):
        raise GraphValidationError("path constraints require a closed PAG")
    raw = pag.topology
    positions = node_positions(raw.nodes)
    required = tuple(normalize_pair(pair, positions, relation="required path") for pair in required_paths)
    forbidden = tuple(normalize_pair(pair, positions, relation="forbidden path") for pair in forbidden_paths)
    targets = tuple(dict.fromkeys(target for _, target in (*required, *forbidden)))
    marks: dict[tuple[str, str], tuple[Mark, Mark]] = {}
    count = 0
    for member in list_mag_equivalence_class(pag, max_members=max_members):
        if any(am is Mark.TAIL and bm is Mark.TAIL for _, am, _, bm in member.topology.edges):
            continue
        reach = {target: member.directed_ancestors_strict(target) for target in targets}
        if any(source not in reach[target] for source, target in required) or any(
            source in reach[target] for source, target in forbidden
        ):
            continue
        count += 1
        for a, _, b, _ in raw.edges:
            edge = member.topology.edge(a, b)
            if edge is None:
                raise RuntimeError("a MAG completion changed the PAG skeleton")
            previous = marks.setdefault((a, b), edge)
            left, right = (old if old is new else Mark.CIRCLE for old, new in zip(previous, edge, strict=True))
            marks[(a, b)] = (left, right)
    if not count:
        return None
    return AncestryConstrainedMAGClass(count, EndpointMarkedGraph(
        nodes=raw.nodes, edges=((a, am, b, bm) for (a, b), (am, bm) in marks.items()),
    ))


@dataclass(frozen=True, slots=True)
class RemovabilityViolation:
    """A conditional-independence query changed by deleting a vertex."""

    statement: CIStatement
    originally_separated: bool
    induced_separated: bool


def find_removability_violation(
    graph: DAG | MaximalAncestralGraph, vertex: str, *, max_queries: int = 100_000,
) -> RemovabilityViolation | None:
    """Compare original and induced separations as in L-MARVEL Definition 4.

    Exhaustively tests pairs and conditioning subsets of remaining vertices.
    A completed search returning ``None`` establishes removability in the
    supplied graph. The numerical bound counts CI statements compared.
    """
    if not isinstance(graph, (DAG, MaximalAncestralGraph)):
        raise GraphValidationError("removability requires a validated DAG or MAG")
    if type(max_queries) is not int or max_queries < 0:
        raise GraphValidationError("max_queries must be a nonnegative integer")
    nodes = graph.topology.nodes
    require_vertex(node_positions(nodes), vertex)
    retained = tuple(other for other in nodes if other != vertex)
    restricted = induced_subgraph(graph, retained)
    queries = 0
    for a, b in combinations(retained, 2):
        pool = tuple(other for other in retained if other not in (a, b))
        for size in range(len(pool) + 1):
            for given in combinations(pool, size):
                queries += 1
                if queries > max_queries:
                    raise SearchBudgetExceeded(f"removability exceeded max_queries={max_queries}")
                original = m_separated(graph, a, b, given)
                altered = m_separated(restricted, a, b, given)
                if original != altered:
                    return RemovabilityViolation(CIStatement(a, b, given), original, altered)
    return None
