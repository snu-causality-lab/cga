"""Exact-feedback reference search for response-only ACIC."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import product
from typing import Literal

from ._validation import node_positions, normalize_seeds, require_vertex
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .mag_listing import list_mag_equivalence_class
from .maximality import MaximalAncestralGraph
from .pag import ClosedPAG
from .response_only_adjustment import (
    ResponseAdjustmentOption,
    _pure_arrows,
    _response_option,
    _subset_budget,
)
from .separator_search import SearchBudgetExceeded
from .visibility import _directed_edge_visibility_path


_FeedbackStatus = Literal["no_directed_effect", "matched", "gbc_failure"]


@dataclass(frozen=True, slots=True)
class ResponseOnlyFeedback:
    """A classified response; matched feedback names one offered conditioning set."""

    status: _FeedbackStatus
    conditioning_set: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in ("no_directed_effect", "matched", "gbc_failure"):
            raise GraphValidationError("unrecognized response-only feedback status")
        if not isinstance(self.conditioning_set, tuple) or any(
            not isinstance(node, str) for node in self.conditioning_set
        ):
            raise GraphValidationError("conditioning_set must be a tuple of vertex labels")
        if self.conditioning_set and self.status != "matched":
            raise GraphValidationError("a conditioning set requires matched feedback")


@dataclass(frozen=True, slots=True)
class ResponseOnlyACICStep:
    """One target, its offered MCSs, and the surviving MAG count after feedback."""

    treatment: str
    conditioning_sets: tuple[tuple[str, ...], ...]
    feedback: ResponseOnlyFeedback
    compatible_mags: int


@dataclass(frozen=True, slots=True)
class ResponseOnlyACICResult:
    """The common endpoint marks and purities supported by the retained states."""

    refinement: EndpointMarkedGraph
    pure_edges: tuple[tuple[str, str], ...]
    steps: tuple[ResponseOnlyACICStep, ...]
    remaining_treatments: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _PurityOption:
    pure: frozenset[tuple[str, str]]
    response: ResponseAdjustmentOption


@dataclass(slots=True)
class _MAGCandidates:
    graph: MaximalAncestralGraph
    pure: frozenset[tuple[str, str]]
    options: dict[str, tuple[_PurityOption, ...]] = field(default_factory=dict)

    def for_treatment(
        self,
        treatment: str,
        outcome: str,
        charge_state: Callable[[], None],
        charge_subset: Callable[[], None],
    ) -> tuple[_PurityOption, ...]:
        if treatment not in self.options:
            raw = self.graph.topology
            children = raw.directed_children(treatment)
            outgoing = tuple((treatment, node) for node in raw.nodes if node in children)
            known = frozenset(edge for edge in outgoing if edge in self.pure)
            unknown = tuple(edge for edge in outgoing if edge not in known)
            options = []
            for flags in product((False, True), repeat=len(unknown)):
                charge_state()
                pure = known | frozenset(edge for edge, flag in zip(unknown, flags, strict=True) if flag)
                options.append(_PurityOption(
                    pure, _response_option(self.graph, treatment, outcome, pure, charge_subset),
                ))
            self.options[treatment] = tuple(options)
        return self.options[treatment]


def _common_marks(
    raw: EndpointMarkedGraph, candidates: list[_MAGCandidates],
) -> EndpointMarkedGraph:
    marks = []
    for left, _, right, _ in raw.edges:
        at_left: set[Mark] = set()
        at_right: set[Mark] = set()
        for candidate in candidates:
            edge = candidate.graph.topology.edge(left, right)
            assert edge is not None
            at_left.add(edge[0])
            at_right.add(edge[1])
        marks.append((
            left, next(iter(at_left)) if len(at_left) == 1 else Mark.CIRCLE,
            right, next(iter(at_right)) if len(at_right) == 1 else Mark.CIRCLE,
        ))
    return EndpointMarkedGraph(nodes=raw.nodes, edges=marks)


def _pending_treatments(
    refinement: EndpointMarkedGraph,
    candidates: list[_MAGCandidates],
    outcome: str,
    observed: set[str],
    charge_state: Callable[[], None],
    charge_subset: Callable[[], None],
) -> dict[str, tuple[tuple[str, ...], ...]]:
    circles = dict.fromkeys(refinement.nodes, 0)
    for left, at_left, right, at_right in refinement.edges:
        circles[left] += int(at_left is Mark.CIRCLE)
        circles[right] += int(at_right is Mark.CIRCLE)
    positions = node_positions(refinement.nodes)

    pending = {}
    possible = refinement.possible_ancestors_strict(outcome)
    for treatment in sorted(refinement.nodes, key=lambda node: (-circles[node], positions[node])):
        if treatment not in possible or treatment in observed:
            continue
        responses = {
            option.response
            for candidate in candidates
            for option in candidate.for_treatment(treatment, outcome, charge_state, charge_subset)
        }
        statuses = {response.status for response in responses}
        sets = [set(response.minimal_conditioning) for response in responses]
        if len(statuses) == 1 and (statuses != {"adjusted"} or set.intersection(*sets)):
            continue
        pending[treatment] = tuple(sorted(
            set.union(*sets),
            key=lambda conditioning: (len(conditioning), tuple(positions[node] for node in conditioning)),
        ))
    return pending


def _retain(
    candidates: list[_MAGCandidates],
    treatment: str,
    feedback: ResponseOnlyFeedback,
) -> list[_MAGCandidates]:
    retained = []
    for candidate in candidates:
        options = []
        for option in candidate.options[treatment]:
            response = option.response
            if feedback.status == "matched":
                keep = feedback.conditioning_set in response.minimal_conditioning
            else:
                keep = response.status == feedback.status
            if keep:
                options.append(option)
        if options:
            candidate.options[treatment] = tuple(options)
            candidate.pure |= options[0].pure.intersection(*(option.pure for option in options[1:]))
            retained.append(candidate)
    if not retained:
        raise GraphValidationError("response feedback has no compatible MAG and purity state")
    return retained


def run_response_only_acic(
    pag: ClosedPAG,
    outcome: str,
    observe: Callable[[str, tuple[tuple[str, ...], ...]], ResponseOnlyFeedback],
    *,
    budget: int | None = None,
    pure_edges: Iterable[tuple[str, str]] = (),
    max_members: int = 10_000,
    max_purity_states: int = 100_000,
    max_subsets: int = 100_000,
) -> ResponseOnlyACICResult:
    """Run a bounded MAG-based variant of Wang–Zhou (2021), Algorithm 2.

    Keep only directed/bidirected MAGs. For each treatment, classify both
    purities of every invisible outgoing arrow whose purity is unknown.
    Visible and supplied pure arrows are fixed. Exact feedback assumes
    that ``no_directed_effect`` means no directed ancestry. Equality of
    experimentally observed and observational response laws alone does not
    establish that premise. Matching a reported MCS to graphical adjustments
    uses the paper's Assumption 1. A GBC failure means a directed effect
    with no qualifying adjustment.

    Unresolved and untested possible ancestors are ranked by their circle
    count, with ties in node order. The budget limits feedback calls.
    The purity-state and subset limits are shared across all treatments
    and iterations. Incompatible feedback or an exhausted search raises.
    """
    if not isinstance(pag, ClosedPAG):
        raise GraphValidationError("ACIC requires a closed PAG")
    if budget is not None and (type(budget) is not int or budget < 0):
        raise GraphValidationError("budget must be a nonnegative integer or None")
    if type(max_purity_states) is not int or max_purity_states < 0:
        raise GraphValidationError("max_purity_states must be a nonnegative integer")
    if not callable(observe):
        raise GraphValidationError("observe must be a feedback callback")

    raw = pag.topology
    positions = node_positions(raw.nodes)
    require_vertex(positions, outcome)
    supplied = _pure_arrows(raw, pure_edges)
    charge_subset = _subset_budget(max_subsets)
    remaining_states = max_purity_states

    def charge_state() -> None:
        nonlocal remaining_states
        if remaining_states == 0:
            raise SearchBudgetExceeded("ACIC exceeded max_purity_states")
        remaining_states -= 1

    candidates = []
    for member in list_mag_equivalence_class(pag, max_members=max_members):
        member_raw = member.topology
        if any(a is b is Mark.TAIL for _, a, _, b in member_raw.edges):
            continue
        visible = frozenset(
            (source, target)
            for source in member_raw.nodes
            for target in member_raw.directed_children(source)
            if _directed_edge_visibility_path(member_raw, source, target) is not None
        )
        candidates.append(_MAGCandidates(member, supplied | visible))
    if not candidates:
        raise GraphValidationError("the PAG has no compatible no-selection MAG")

    steps: list[ResponseOnlyACICStep] = []
    observed: set[str] = set()
    while True:
        refinement = _common_marks(raw, candidates)
        pending = _pending_treatments(refinement, candidates, outcome, observed, charge_state, charge_subset)
        if not pending or (budget is not None and len(steps) == budget):
            break

        treatment, offered = next(iter(pending.items()))
        feedback = observe(treatment, offered)
        if not isinstance(feedback, ResponseOnlyFeedback):
            raise GraphValidationError("observe must return ResponseOnlyFeedback")
        if feedback.status == "matched":
            selected = normalize_seeds(positions, feedback.conditioning_set)
            normalized = tuple(node for node in raw.nodes if node in selected)
            if normalized not in offered:
                raise GraphValidationError("matched set is not compatible with the offered conditioning sets")
            feedback = ResponseOnlyFeedback("matched", normalized)

        candidates = _retain(candidates, treatment, feedback)
        observed.add(treatment)
        steps.append(ResponseOnlyACICStep(treatment, offered, feedback, len(candidates)))

    common_pure = candidates[0].pure.intersection(*(candidate.pure for candidate in candidates[1:]))
    ordered_pure = tuple(sorted(common_pure, key=lambda edge: (positions[edge[0]], positions[edge[1]])))
    return ResponseOnlyACICResult(refinement, ordered_pure, tuple(steps), tuple(pending))
