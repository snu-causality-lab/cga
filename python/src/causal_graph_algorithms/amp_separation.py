"""AMP p-separation by the active-trail criterion."""

from collections.abc import Iterable, Iterator
from enum import Enum, auto

from .chain_graph import ChainGraph
from .errors import SeparationDomainError
from .separation import _directed_ancestors_reflexive, _edge_atoms, _normalize_query_sets


class _Incidence(Enum):
    HEAD = auto()
    TAIL = auto()
    LINE = auto()


_IncidentEdge = tuple[str, _Incidence, _Incidence]


def amp_p_separated_sets(
    graph: ChainGraph,
    left: str | Iterable[str],
    right: str | Iterable[str],
    given: str | Iterable[str] = (),
) -> bool:
    """Test AMP p-separation by scanning vertex-simple trails.

    Endpoint sets are nonempty. The endpoint sets and conditioning set
    are pairwise disjoint. The search follows Definition 3.1 of Levitz,
    Perlman and Madigan (2001) with the corrected Table 2 (2003).
    """
    if not isinstance(graph, ChainGraph):
        raise SeparationDomainError("AMP p-separation requires a validated chain graph")
    topology = graph.topology
    left_set, right_set, given_set = _normalize_query_sets(topology.nodes, left, right, given)
    atoms = _edge_atoms(topology)
    ancestors = _directed_ancestors_reflexive(topology.nodes, atoms, given_set)

    adjacency: dict[str, list[_IncidentEdge]] = {vertex: [] for vertex in topology.nodes}
    with_unconditioned_parent: set[str] = set()
    for a, arrow_a, b, arrow_b in atoms:
        if arrow_a:
            at_a, at_b = _Incidence.HEAD, _Incidence.TAIL
            if b not in given_set:
                with_unconditioned_parent.add(a)
        elif arrow_b:
            at_a, at_b = _Incidence.TAIL, _Incidence.HEAD
            if a not in given_set:
                with_unconditioned_parent.add(b)
        else:
            at_a = at_b = _Incidence.LINE
        adjacency[a].append((b, at_a, at_b))
        adjacency[b].append((a, at_b, at_a))

    for source in left_set:
        trail = {source}
        pending: list[tuple[str, _Incidence | None, Iterator[_IncidentEdge]]] = [
            (source, None, iter(adjacency[source])),
        ]
        while pending:
            current, incoming, edges = pending[-1]
            edge = next(edges, None)
            if edge is None:
                pending.pop()
                trail.remove(current)
                continue
            neighbor, outgoing, next_incoming = edge
            if neighbor in trail or neighbor in left_set:
                continue
            if incoming is not None:
                marks = (incoming, outgoing)
                head_no_tail = _Incidence.HEAD in marks and _Incidence.TAIL not in marks
                if head_no_tail:
                    if current not in ancestors:
                        continue
                elif current in given_set and not (
                    incoming is outgoing is _Incidence.LINE and current in with_unconditioned_parent
                ):
                    continue
            if neighbor in right_set:
                return False
            trail.add(neighbor)
            pending.append((neighbor, next_incoming, iter(adjacency[neighbor])))
    return True


def amp_p_separated(
    graph: ChainGraph,
    left: str,
    right: str,
    given: str | Iterable[str] = (),
) -> bool:
    """Return whether two distinct vertices are AMP p-separated."""
    return amp_p_separated_sets(graph, (left,), (right,), given)
