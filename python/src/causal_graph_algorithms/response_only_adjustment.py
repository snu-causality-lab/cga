"""Exact small-class searches for graph distinctions in response-only experiments."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from ._validation import node_positions, normalize_pair, require_vertex
from .conversion import endpoint_marked_to_directed_bidirected
from .directed_bidirected import DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .mag_listing import list_mag_equivalence_class
from .maximality import MaximalAncestralGraph
from .pag import ClosedPAG
from .separation import m_separated_sets
from .separator_search import SearchBudgetExceeded
from .subgraph import induced_subgraph
from .visibility import _directed_edge_visibility_path


@dataclass(frozen=True, slots=True)
class ResponseAdjustmentOption:
    """One treatment-mark pattern and its generalized back-door analysis."""

    treatment_marks: tuple[tuple[str, Mark], ...]
    status: Literal["no_directed_effect", "gbc_failure", "adjusted"]
    d_sep: tuple[str, ...]
    minimal_conditioning: tuple[tuple[str, ...], ...]


def _response_labels(graph: EndpointMarkedGraph, treatment: str, outcome: str) -> None:
    positions = node_positions(graph.nodes)
    require_vertex(positions, treatment)
    require_vertex(positions, outcome)
    if treatment == outcome:
        raise GraphValidationError("treatment and outcome must be distinct")


def _pure_arrows(
    graph: EndpointMarkedGraph, edges: Iterable[tuple[str, str]],
) -> frozenset[tuple[str, str]]:
    positions = node_positions(graph.nodes)
    normalized = frozenset(normalize_pair(edge, positions, relation="pure") for edge in edges)
    if any(graph.edge(a, b) != (Mark.TAIL, Mark.ARROW) for a, b in normalized):
        raise GraphValidationError("purity requires a declared directed edge")
    return normalized


def _subset_budget(max_subsets: int) -> Callable[[], None]:
    if type(max_subsets) is not int or max_subsets < 0:
        raise GraphValidationError("max_subsets must be a nonnegative integer")
    remaining = max_subsets

    def charge() -> None:
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise SearchBudgetExceeded("response-adjustment subset search exceeds max_subsets")

    return charge


def _d_sep(graph: DirectedBidirectedGraph, treatment: str, outcome: str) -> frozenset[str]:
    ancestors = graph.directed_ancestors_reflexive((treatment, outcome))
    ancestral = induced_subgraph(graph, ancestors)
    # The first step can use any edge. Continuation requires an arrowhead
    # into the current vertex, and two adjacent internal colliders must
    # share a bidirected edge. Parents can serve as terminal vertices.
    reached = set(ancestral.directed_children(treatment) | ancestral.bidirected_neighbors(treatment))
    pending = list(reached)
    while pending:
        current = pending.pop()
        new = ancestral.bidirected_neighbors(current) - reached - {treatment}
        reached.update(new)
        pending.extend(new)
    endpoints = set(reached)
    for node in reached | {treatment}:
        endpoints.update(ancestral.directed_parents(node))
    return frozenset(endpoints - {treatment})


def _response_option(
    mag: MaximalAncestralGraph,
    treatment: str,
    outcome: str,
    pure: frozenset[tuple[str, str]],
    charge: Callable[[], None],
) -> ResponseAdjustmentOption:
    raw = mag.topology
    marks = []
    for neighbor in raw.nodes:
        if (edge := raw.edge(treatment, neighbor)) is not None:
            marks.append((neighbor, edge[0]))
    mark_choices = tuple(marks)
    graph = endpoint_marked_to_directed_bidirected(raw)
    descendants = graph.directed_descendants_strict(treatment)
    if outcome not in descendants:
        return ResponseAdjustmentOption(mark_choices, "no_directed_effect", (), ())
    removed = {
        (a, b) for a, b in graph.directed if a == treatment
        and ((a, b) in pure or _directed_edge_visibility_path(raw, a, b) is not None)
    }
    mutilated = DirectedBidirectedGraph(
        nodes=graph.nodes, directed=graph.directed - removed, bidirected=graph.bidirected,
    )
    d_sep = _d_sep(mutilated, treatment, outcome)
    ordered = tuple(vertex for vertex in raw.nodes if vertex in d_sep)
    if d_sep & descendants:
        return ResponseAdjustmentOption(mark_choices, "gbc_failure", ordered, ())

    minimal: list[tuple[str, ...]] = []
    for size in range(len(ordered) + 1):
        for chosen in combinations(ordered, size):
            charge()
            chosen_set = frozenset(chosen)
            if any(chosen_set.issuperset(previous) for previous in minimal):
                continue
            remainder = d_sep - chosen_set
            if not remainder or m_separated_sets(mag, outcome, remainder, (treatment, *chosen)):
                minimal.append(chosen)
    return ResponseAdjustmentOption(mark_choices, "adjusted", ordered, tuple(minimal))


def response_adjustment_for_mag(
    mag: MaximalAncestralGraph,
    treatment: str,
    outcome: str,
    *,
    pure_edges: Iterable[tuple[str, str]] = (),
    max_subsets: int = 100_000,
) -> ResponseAdjustmentOption:
    """Evaluate Wang–Zhou (2021), Definitions 1–2 and Proposition 1, on a MAG.

    Visible treatment arrows and any additional declared pure treatment
    arrows are removed for D-SEP. Minimal conditioning is checked by
    m-separation in the original MAG. The MAG must have no selection edges.
    """
    if not isinstance(mag, MaximalAncestralGraph):
        raise GraphValidationError("response adjustment requires a validated MAG")
    raw = mag.topology
    if any(a is Mark.TAIL and b is Mark.TAIL for _, a, _, b in raw.edges):
        raise GraphValidationError("response adjustment requires a MAG without selection edges")
    _response_labels(raw, treatment, outcome)
    return _response_option(
        mag, treatment, outcome, _pure_arrows(raw, pure_edges), _subset_budget(max_subsets),
    )


def possible_response_adjustments(
    pag: ClosedPAG,
    treatment: str,
    outcome: str,
    *,
    refinement: EndpointMarkedGraph | None = None,
    pure_edges: Iterable[tuple[str, str]] = (),
    max_members: int = 10_000,
    max_subsets: int = 100_000,
) -> tuple[ResponseAdjustmentOption, ...]:
    """Enumerate response-only adjustment distinctions in a bounded MAG class.

    ``refinement`` may replace circle marks in the closed PAG, keeping its
    skeleton and fixed marks. The search lists all no-selection MAG members
    that satisfy the refinement, and groups identical treatment-mark and
    adjustment results. It uses Wang–Zhou's §3.1 completion route rather than
    the subsequent local search. Distributional equality is not tested.
    """
    if not isinstance(pag, ClosedPAG):
        raise GraphValidationError("response adjustment enumeration requires a closed PAG")
    raw = pag.topology
    _response_labels(raw, treatment, outcome)
    if refinement is not None:
        if (not isinstance(refinement, EndpointMarkedGraph) or set(refinement.nodes) != set(raw.nodes)
                or len(refinement.edges) != len(raw.edges)):
            raise GraphValidationError("a PMAG refinement must keep the PAG skeleton")
        for a, a_mark, b, b_mark in raw.edges:
            edge = refinement.edge(a, b)
            if edge is None or any(old is not Mark.CIRCLE and old is not new
                                   for old, new in zip((a_mark, b_mark), edge)):
                raise GraphValidationError("a PMAG refinement must preserve the PAG skeleton and fixed marks")
    view = raw if refinement is None else refinement
    pure = _pure_arrows(view, pure_edges)
    charge = _subset_budget(max_subsets)
    options = dict.fromkeys(
        _response_option(member, treatment, outcome, pure, charge)
        for member in list_mag_equivalence_class(pag, max_members=max_members)
        if not any(a is Mark.TAIL and b is Mark.TAIL for _, a, _, b in member.topology.edges)
        and all(
            (member_edge := member.topology.edge(a, b)) is not None
            and all(old is Mark.CIRCLE or old is new for old, new in zip((a_mark, b_mark), member_edge))
            for a, a_mark, b, b_mark in view.edges
        )
    )
    if not options:
        raise GraphValidationError("the PMAG refinement has no compatible no-selection MAG")
    return tuple(options)
