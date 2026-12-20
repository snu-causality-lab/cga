"""Orientation and experiment design on bounded MAG classes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from math import fsum, log

from .active_design import _entropy_product
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import PAGDomainError
from .mag_listing import (
    _LISTING_RULES,
    _bidirected,
    _circle_neighbors,
    _has_unbridged_path,
    _separators_from_member,
    list_mag_equivalence_class,
)
from .maximality import MaximalAncestralGraph
from .pag import ClosedPAG, _Conclusion, _PAGState, _zhang_pd_step
from .separator_search import SearchBudgetExceeded


@dataclass(frozen=True, slots=True)
class MAGBackgroundKnowledgeResult:
    """A sound PMG refinement of the observational PAG under supplied marks."""

    pag: ClosedPAG
    topology: EndpointMarkedGraph
    compatible_count: int
    applied_rules: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MAGLocalInterventionScore:
    """Shannon entropy in nats and sizes of all local-mark outcomes."""

    vertex: str
    outcome_counts: tuple[int, ...]
    entropy: float


def _r17(state: _PAGState) -> list[_Conclusion]:
    """Section 4 with at, other, middle, and outside as A, B, C, and D."""
    conclusions: list[_Conclusion] = []
    for at in state.nodes:
        for other in _circle_neighbors(state, at):
            for middle in state.ordered_neighbors(at):
                if state.mark(middle, other) is not Mark.TAIL:
                    continue
                outside_neighbors = state.neighbors[at] & state.neighbors[middle]
                outside_neighbors -= state.neighbors[other] | {other}
                if any(state.mark(outside, middle) is Mark.TAIL for outside in outside_neighbors):
                    conclusions.append((at, other, Mark.TAIL))
                    break
    return conclusions


def _minimal_pd_first_steps(state: _PAGState, source: str, target: str) -> tuple[str, ...]:
    if state.adjacent(source, target):
        return (target,) if _zhang_pd_step(state, source, target) else ()

    first_steps = []
    for first in state.ordered_neighbors(source):
        if not _zhang_pd_step(state, source, first):
            continue
        pending: list[tuple[str, ...]] = [(source, first)]
        while pending:
            path = pending.pop()
            if path[-1] == target:
                first_steps.append(first)
                break
            for vertex in state.ordered_neighbors(path[-1]):
                if (
                    vertex not in path
                    and _zhang_pd_step(state, path[-1], vertex)
                    and not any(state.adjacent(vertex, old) for old in path[:-1])
                ):
                    pending.append((*path, vertex))
    return tuple(first_steps)


def _r18(state: _PAGState) -> list[_Conclusion]:
    conclusions: list[_Conclusion] = []
    for at in state.nodes:
        for other in _circle_neighbors(state, at):
            if state.mark(other, at) is not Mark.ARROW:
                continue
            for source in state.ordered_neighbors(other):
                if not _bidirected(state, source, other):
                    continue
                first_steps = _minimal_pd_first_steps(state, source, at)
                eligible = _circle_neighbors(state, source)
                if any(
                    not state.adjacent(a, b)
                    or _has_unbridged_path(state, anchors=(a, b), eligible_body=eligible)
                    for a, b in combinations(first_steps, 2)
                ):
                    conclusions.append((at, other, Mark.ARROW))
                    break
    return conclusions


def _mark_matches(topology: EndpointMarkedGraph, at: str, other: str, mark: Mark) -> bool:
    actual = topology.edge(at, other)
    return actual is not None and actual[0] is mark


def _compatible_class(
    pag: ClosedPAG,
    endpoint_marks: Mapping[tuple[str, str], Mark] | None,
    *,
    max_members: int,
    max_nodes: int,
    max_circle_endpoints: int,
) -> tuple[dict[tuple[str, str], Mark], tuple[MaximalAncestralGraph, ...]]:
    if not isinstance(pag, ClosedPAG):
        raise PAGDomainError("MAG background knowledge requires a validated ClosedPAG")
    for name, limit in (("max_nodes", max_nodes), ("max_circle_endpoints", max_circle_endpoints)):
        if type(limit) is not int or limit < 0:
            raise PAGDomainError(f"{name} must be a nonnegative integer")
    if len(pag.topology.nodes) > max_nodes:
        raise SearchBudgetExceeded("PAG exceeds max_nodes")
    circle_count = sum(
        mark is Mark.CIRCLE
        for _, left, _, right in pag.topology.edges
        for mark in (left, right)
    )
    if circle_count > max_circle_endpoints:
        raise SearchBudgetExceeded("PAG exceeds max_circle_endpoints")

    if endpoint_marks is not None and not isinstance(endpoint_marks, Mapping):
        raise PAGDomainError("endpoint_marks must be a mapping")
    knowledge: dict[tuple[str, str], Mark] = {}
    for pair, mark in (endpoint_marks or {}).items():
        if not isinstance(pair, tuple) or len(pair) != 2 or not all(
            isinstance(node, str) and node in pag.topology.nodes for node in pair
        ):
            raise PAGDomainError("endpoint knowledge must name two vertices in the PAG")
        if mark is not Mark.TAIL and mark is not Mark.ARROW:
            raise PAGDomainError("endpoint knowledge must specify a tail or arrowhead")
        at, other = pair
        actual = pag.topology.edge(at, other)
        if actual is None:
            raise PAGDomainError("endpoint knowledge requires a PAG adjacency")
        if actual[0] is not Mark.CIRCLE and actual[0] is not mark:
            raise PAGDomainError("endpoint knowledge is inconsistent with the PAG")
        knowledge[pair] = mark

    compatible = tuple(
        graph
        for graph in list_mag_equivalence_class(pag, max_members=max_members)
        if all(_mark_matches(graph.topology, *pair, mark) for pair, mark in knowledge.items())
    )
    if not compatible:
        raise PAGDomainError("endpoint knowledge is inconsistent with every MAG in the class")
    return knowledge, compatible


def orient_mag_background_knowledge(
    pag: ClosedPAG,
    *,
    endpoint_marks: Mapping[tuple[str, str], Mark],
    max_members: int,
    max_nodes: int = 12,
    max_circle_endpoints: int = 16,
) -> MAGBackgroundKnowledgeResult:
    """Apply the Wang–Du–Zhou R1–R18 closure with a bounded MAG-class check.

    An ordered key `(at, other)` specifies the mark at `at` on that edge.
    Definite marks in the result agree with all surviving MAGs. Other
    invariant marks can remain circles. The result retains the original PAG.
    The member budget applies before restricting the class.
    """
    knowledge, compatible = _compatible_class(
        pag, endpoint_marks, max_members=max_members, max_nodes=max_nodes,
        max_circle_endpoints=max_circle_endpoints,
    )
    state = _PAGState.from_topology(
        pag.topology, separators=_separators_from_member(pag, compatible[0])
    )
    state.marks.update(knowledge)
    applied_rules: set[int] = set()
    rules = (*_LISTING_RULES, _r17, _r18)
    while True:
        changed = False
        for number, rule in enumerate(rules, start=1):
            conclusions = rule(state)
            if any(
                not _mark_matches(graph.topology, at, other, mark)
                for at, other, mark in conclusions
                for graph in compatible
            ):
                raise RuntimeError(f"R{number} contradicts a surviving MAG")
            if state.apply(number, conclusions):
                applied_rules.add(number)
                changed = True
        if not changed:
            break
    return MAGBackgroundKnowledgeResult(
        pag, state.topology(), len(compatible), tuple(sorted(applied_rules))
    )


def rank_mag_local_interventions(
    pag: ClosedPAG,
    *,
    max_members: int,
    endpoint_marks: Mapping[tuple[str, str], Mark] | None = None,
    max_nodes: int = 12,
    max_circle_endpoints: int = 16,
) -> tuple[MAGLocalInterventionScore, ...]:
    """Rank vertices by Shannon entropy of their incident marks in the MAG class.

    Each surviving graph has equal weight. The observation reveals the marks
    at the selected vertex on all of its edges. Ties follow PAG vertex order.
    """
    _, compatible = _compatible_class(
        pag, endpoint_marks, max_members=max_members, max_nodes=max_nodes,
        max_circle_endpoints=max_circle_endpoints,
    )
    nodes = pag.topology.nodes
    outcomes: dict[str, Counter[tuple[Mark, ...]]] = {node: Counter() for node in nodes}
    for graph in compatible:
        signatures: dict[str, list[Mark]] = {node: [] for node in nodes}
        for left, at_left, right, at_right in graph.topology.edges:
            signatures[left].append(at_left)
            signatures[right].append(at_right)
        for node in nodes:
            outcomes[node][tuple(signatures[node])] += 1

    scores = []
    for node in nodes:
        counts = tuple(sorted(outcomes[node].values(), reverse=True))
        masses = tuple(count / len(compatible) for count in counts)
        entropy = -fsum(p * log(p) for p in masses)
        scores.append(MAGLocalInterventionScore(node, counts, entropy))
    return tuple(sorted(scores, key=lambda score: _entropy_product(score.outcome_counts)))
