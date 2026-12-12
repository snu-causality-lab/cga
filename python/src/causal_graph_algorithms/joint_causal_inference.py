"""Graph operations for JCI123 of Mooij, Magliacane and Claassen (2020)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations

from ._validation import node_positions, normalize_seeds
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .visibility import _directed_edge_visibility_path


_ARROW = (Mark.TAIL, Mark.ARROW)
_CONTEXT_EDGE = (Mark.ARROW, Mark.ARROW)
_CIRCLE = (Mark.CIRCLE, Mark.CIRCLE)
_POSSIBLE_ARROW = (_ARROW, _CIRCLE, (Mark.CIRCLE, Mark.ARROW))


def jci123_context_skeleton(
    skeleton: EndpointMarkedGraph, *, context: str | Iterable[str],
) -> EndpointMarkedGraph:
    """Set the context marks and the context clique of an FCI skeleton.

    Supply a circle-marked graph on both context and system vertices. JCI
    Assumptions 1–3 and no selection bias imply bidirected context edges
    and arrows from context to system. System marks remain circles.
    """
    if not isinstance(skeleton, EndpointMarkedGraph) or any(
        (a, b) != _CIRCLE for _, a, _, b in skeleton.edges
    ):
        raise GraphValidationError("JCI123 requires a circle-marked skeleton")
    contexts = normalize_seeds(node_positions(skeleton.nodes), context)
    edges = []
    for left, a, right, b in skeleton.edges:
        if left in contexts and right in contexts:
            continue
        if left in contexts:
            a, b = _ARROW
        elif right in contexts:
            b, a = _ARROW
        edges.append((left, a, right, b))
    edges.extend(
        (left, Mark.ARROW, right, Mark.ARROW)
        for left, right in combinations((v for v in skeleton.nodes if v in contexts), 2)
    )
    return EndpointMarkedGraph(nodes=skeleton.nodes, edges=edges)


@dataclass(frozen=True, slots=True)
class ContextTargetReadout:
    context: str
    confirmed_targets: tuple[str, ...]
    confirmed_non_targets: tuple[str, ...]
    unresolved: tuple[str, ...]


def _visible_if_directed(graph: EndpointMarkedGraph, source: str, target: str) -> bool:
    if graph.edge(source, target) == _ARROW:
        candidate = graph
    else:
        pair = {source, target}
        remaining = tuple(edge for edge in graph.edges if {edge[0], edge[2]} != pair)
        candidate = EndpointMarkedGraph(
            nodes=graph.nodes, edges=(*remaining, (source, Mark.TAIL, target, Mark.ARROW)),
        )
    return _directed_edge_visibility_path(candidate, source, target) is not None


def jci123_direct_targets(
    graph: EndpointMarkedGraph, *, context: str | Iterable[str],
) -> tuple[ContextTargetReadout, ...]:
    """Apply Proposition 42 to an oracle FCI-JCI123 DPAG with no selection.

    The caller supplies the DPAG produced from an acyclic SCM under JCI
    Assumptions 0–3 and faithfulness. The result follows graph order.
    Unresolved entries are those left open by the proposition's two tests.
    """
    if not isinstance(graph, EndpointMarkedGraph):
        raise GraphValidationError("JCI123 target readout requires DPAG topology")
    if any((a, b) == (Mark.TAIL, Mark.TAIL) for _, a, _, b in graph.edges):
        raise GraphValidationError("JCI123 target readout requires no selection edges")
    contexts = normalize_seeds(node_positions(graph.nodes), context)
    context_order = tuple(v for v in graph.nodes if v in contexts)
    system = tuple(v for v in graph.nodes if v not in contexts)
    if any(graph.edge(a, b) != _CONTEXT_EDGE for a, b in combinations(context_order, 2)):
        raise GraphValidationError("JCI123 context vertices must form a bidirected clique")

    rows = []
    for source in context_order:
        edges = {target: graph.edge(source, target) for target in system}
        if any(marks is not None and marks != _ARROW for marks in edges.values()):
            raise GraphValidationError("JCI123 context edges must point from context to system")
        children = tuple(target for target, marks in edges.items() if marks is not None)
        definite = tuple(
            target for target in children
            if all(
                _visible_if_directed(graph, intermediate, target)
                for intermediate in children if graph.edge(intermediate, target) in _POSSIBLE_ARROW
            )
        )
        rows.append(ContextTargetReadout(
            source, definite, tuple(v for v in system if edges[v] is None),
            tuple(v for v in children if v not in definite),
        ))
    return tuple(rows)
