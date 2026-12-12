"""Transitive reduction by interventional path queries."""
from __future__ import annotations

from collections.abc import Callable, Iterable

from ._validation import normalize_nodes
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .errors import GraphValidationError
from .identification import _topological_order


def learn_interventional_transitive_reduction(
    nodes: Iterable[str], path_query: Callable[[str, str], bool],
) -> DAG:
    """Reduce the positive answers of a partially correct path oracle.

    Bello–Honorio (2018), Algorithm 1. The interventional oracle detects
    every edge of the generating DAG's transitive reduction and never
    asserts a nonexistent directed path. It can omit other ancestor pairs.
    """
    labels = normalize_nodes(nodes)
    if not callable(path_query):
        raise GraphValidationError("supply a directed path oracle")
    positive = []
    for source in labels:
        for target in labels:
            if source != target:
                response = path_query(source, target)
                if type(response) is not bool:
                    raise GraphValidationError("path oracle must return bool values")
                if response:
                    positive.append((source, target))
    topology = DAG.from_graph(DirectedBidirectedGraph(nodes=labels, directed=positive)).topology
    order = _topological_order(topology)
    positions = {node: index for index, node in enumerate(order)}
    children: dict[str, list[str]] = {node: [] for node in labels}
    for source, target in positive:
        children[source].append(target)
    descendants = {node: 0 for node in labels}
    reduced = []
    for source in reversed(order):
        for child in sorted(children[source], key=positions.__getitem__):
            bit = 1 << positions[child]
            if not descendants[source] & bit:
                reduced.append((source, child))
                descendants[source] |= descendants[child] | bit
    return DAG.from_graph(DirectedBidirectedGraph(nodes=labels, directed=reduced))
