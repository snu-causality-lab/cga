"""Conditional causal identification on a no-selection PAG (R-86 CIDP)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import Literal, TypeAlias

from ._immutable import _ImmutableValue
from ._validation import normalize_seeds
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import IdentificationDomainError
from .pag import CausalPAG
from .pag_identification import NonIdentifiedPAGEffect, _PAGContext, identify_pag_causal_effect
from .probability import Probability, ProbabilityExpression, Product, Ratio, Summation
from .separator_search import SearchBudgetExceeded


@dataclass(frozen=True, slots=True)
class PAGRuleTwoExchange(_ImmutableValue):
    """Variables moved together by one successful Rule 2 test."""

    variables: tuple[str, ...]
    direction: Literal["action_to_observation", "observation_to_action"]


@dataclass(frozen=True, slots=True)
class _PAGConditionalQuery(_ImmutableValue):
    graph: CausalPAG
    outcomes: tuple[str, ...]
    interventions: tuple[str, ...]
    conditioned_on: tuple[str, ...]
    exchanges: tuple[PAGRuleTwoExchange, ...]


@dataclass(frozen=True, slots=True)
class IdentifiedConditionalPAGEffect(_PAGConditionalQuery):
    """An observational formula for a conditional effect in the PAG."""

    formula: ProbabilityExpression


@dataclass(frozen=True, slots=True)
class UnresolvedConditionalPAGEffect(_PAGConditionalQuery):
    """CIDP stopped at the shown step before obtaining a formula."""

    stage: Literal["action_exchange", "marginal_idp"]
    blocked_exchange: tuple[str, ...] = ()
    definite_connecting_path: tuple[str, ...] = ()
    marginal_failure: NonIdentifiedPAGEffect | None = None


PAGConditionalIdentificationResult: TypeAlias = IdentifiedConditionalPAGEffect | UnresolvedConditionalPAGEffect


def _rule_two_graph(
    context: _PAGContext, actions: frozenset[str], moved: frozenset[str],
) -> EndpointMarkedGraph:
    edges = []
    for left in context.nodes:
        for right in context.neighbors[left]:
            if context.positions[left] >= context.positions[right]:
                continue
            left_mark, right_mark = context.marks[left, right], context.marks[right, left]
            if (left in actions and left_mark is Mark.ARROW) or (right in actions and right_mark is Mark.ARROW):
                continue
            outgoing = (left in moved and (left_mark, right_mark) == (Mark.TAIL, Mark.ARROW)) or (
                right in moved and (left_mark, right_mark) == (Mark.ARROW, Mark.TAIL)
            )
            if outgoing:
                if context.edge_is_visible(left, right):
                    continue
                left_mark = right_mark = Mark.ARROW
            edges.append((left, left_mark, right, right_mark))
    return EndpointMarkedGraph(nodes=context.nodes, edges=edges)


def _definite_connecting_path(
    graph: EndpointMarkedGraph,
    left: frozenset[str],
    right: frozenset[str],
    given: frozenset[str],
    count_extension: Callable[[], None],
) -> tuple[str, ...]:
    ancestors = graph.directed_ancestors_reflexive(given)
    marks: dict[str, dict[str, Mark]] = {node: {} for node in graph.nodes}
    for a, at_a, b, at_b in graph.edges:
        marks[a][b] = at_a
        marks[b][a] = at_b

    def open_triple(a: str, b: str, c: str) -> bool:
        near, far = marks[b][a], marks[b][c]
        if near is far is Mark.ARROW:
            return b in ancestors
        return b not in given and (
            Mark.TAIL in (near, far) or (near is far is Mark.CIRCLE and c not in marks[a])
        )

    for start in graph.nodes:
        if start not in left:
            continue
        path = [start]
        visited = {start}
        stack = [iter(marks[start])]
        while stack:
            following = next(stack[-1], None)
            if following is None:
                stack.pop()
                visited.remove(path.pop())
                continue
            if following in visited or following in left:
                continue
            count_extension()
            if len(path) > 1 and not open_triple(path[-2], path[-1], following):
                continue
            if following in right:
                return (*path, following)
            path.append(following)
            visited.add(following)
            stack.append(iter(marks[following]))
    return ()


def identify_pag_conditional_effect(
    graph: CausalPAG,
    *,
    outcomes: str | Iterable[str],
    interventions: str | Iterable[str] = (),
    conditioned_on: str | Iterable[str] = (),
    max_path_extensions: int = 100_000,
) -> PAGConditionalIdentificationResult:
    """Apply Jaber et al. (2022), Algorithm 2, on a no-selection causal PAG.

    Successful Rule 2 exchanges are followed by marginal IDP and normalization
    on the query support. A stopped procedure reports its phase and evidence.
    An initially empty evidence set delegates directly to marginal IDP.
    The budget counts simple-path extensions across the Rule 2 tests and
    raises ``SearchBudgetExceeded`` when exhausted.
    """
    if not isinstance(graph, CausalPAG):
        raise IdentificationDomainError("conditional identification requires a causal PAG proof view")
    if type(max_path_extensions) is not int or max_path_extensions < 0:
        raise IdentificationDomainError("max_path_extensions must be a nonnegative integer")
    context = _PAGContext(graph)
    retained = frozenset(context.nodes)
    y = normalize_seeds(context.positions, outcomes)
    x = normalize_seeds(context.positions, interventions)
    z = normalize_seeds(context.positions, conditioned_on)
    if any(first & second for first, second in combinations((y, x, z), 2)):
        raise IdentificationDomainError("outcomes, interventions and conditioned_on must be disjoint")
    original = graph, context.ordered(y), context.ordered(x), context.ordered(z)
    if not y:
        return IdentifiedConditionalPAGEffect(*original, (), Product(()))
    if not x:
        return IdentifiedConditionalPAGEffect(*original, (), Probability(original[1], conditioned_on=original[3]))

    exchanges: list[PAGRuleTwoExchange] = []
    extensions = 0

    def count_extension() -> None:
        nonlocal extensions
        if extensions == max_path_extensions:
            raise SearchBudgetExceeded(f"CIDP exceeded max_path_extensions={max_path_extensions}")
        extensions += 1

    def blocking_path(actions: frozenset[str], moved: frozenset[str], evidence: frozenset[str]) -> tuple[str, ...]:
        return _definite_connecting_path(_rule_two_graph(context, actions, moved), moved, y, actions | evidence,
                                         count_extension)

    if z:
        buckets = tuple(frozenset(bucket) for bucket in context.circle_buckets(retained))
        # Lines 1–7 move actions to evidence in buckets that straddle D.
        while True:
            ancestors = context.possible_ancestors(y | z, retained - x)
            straddling = next((bucket for bucket in buckets if bucket & ancestors and bucket - ancestors), None)
            if straddling is None:
                break
            moved = straddling & x
            assert moved
            path = blocking_path(x - moved, moved, z)
            if path:
                return UnresolvedConditionalPAGEffect(
                    *original, tuple(exchanges), "action_exchange", context.ordered(moved), path,
                )
            exchanges.append(PAGRuleTwoExchange(context.ordered(moved), "action_to_observation"))
            x, z = x - moved, z | moved

        # Lines 8–9 move each admissible evidence subset of a full bucket.
        while True:
            evidence_move = next((members for bucket in buckets if (members := bucket & z)
                                  and not blocking_path(x, members, z - members)), None)
            if evidence_move is None:
                break
            exchanges.append(PAGRuleTwoExchange(context.ordered(evidence_move), "observation_to_action"))
            x, z = x | evidence_move, z - evidence_move

    marginal = identify_pag_causal_effect(graph, outcomes=y | z, interventions=x)
    if isinstance(marginal, NonIdentifiedPAGEffect):
        return UnresolvedConditionalPAGEffect(*original, tuple(exchanges), "marginal_idp", marginal_failure=marginal)
    formula = marginal.formula
    if z:
        formula = Ratio(formula, Summation(original[1], formula))
    return IdentifiedConditionalPAGEffect(*original, tuple(exchanges), formula)
