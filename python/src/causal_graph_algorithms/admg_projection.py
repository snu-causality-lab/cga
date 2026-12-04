"""The same-vertex observational ADMG-to-MAG projection of Hu and Evans."""

from __future__ import annotations

from itertools import combinations

from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG
from .endpoint_marked import EndpointEdge, EndpointMarkedGraph, Mark
from .errors import AncestralDomainError
from .maximality import MaximalAncestralGraph


def _district_within(
    start: str, allowed: frozenset[str], spouses: dict[str, set[str]],
) -> set[str]:
    district = {start}
    pending = [start]
    while pending:
        vertex = pending.pop()
        for adjacent in spouses[vertex]:
            if adjacent in allowed and adjacent not in district:
                district.add(adjacent)
                pending.append(adjacent)
    return district


def admg_to_mag(
    graph: AcyclicDirectedBidirectedGraph | DAG,
) -> MaximalAncestralGraph:
    """Project a known ADMG to an observationally equivalent MAG.

    Hu–Evans Algorithm 2 preserves the vertex order, directed ancestry,
    and all m-separations. It may change individual edges, including bows.
    """
    if not isinstance(graph, (AcyclicDirectedBidirectedGraph, DAG)):
        raise AncestralDomainError("ADMG-to-MAG projection requires a validated ADMG or DAG")
    topology = graph.topology
    ancestors = {v: topology.directed_ancestors_reflexive(v) for v in topology.nodes}
    district_of = {v: district for district in topology.districts() for v in district}
    spouses: dict[str, set[str]] = {v: set() for v in topology.nodes}
    for a, b in topology.bidirected:
        spouses[a].add(b)
        spouses[b].add(a)

    edges: list[EndpointEdge] = []
    for vertex in topology.nodes:
        district = _district_within(vertex, ancestors[vertex], spouses)
        tail = (district - {vertex}) | topology.external_directed_parents(district)
        edges.extend((parent, Mark.TAIL, vertex, Mark.ARROW) for parent in tail)

    for a, b in combinations(topology.nodes, 2):
        if a in ancestors[b] or b in ancestors[a] or b not in district_of[a]:
            continue
        ancestral_district = _district_within(a, ancestors[a] | ancestors[b], spouses)
        if b in ancestral_district:
            edges.append((a, Mark.ARROW, b, Mark.ARROW))

    return MaximalAncestralGraph.from_graph(EndpointMarkedGraph(nodes=topology.nodes, edges=edges))
