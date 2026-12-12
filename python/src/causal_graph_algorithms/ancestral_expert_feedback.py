"""Fixed-confidence expert feedback for directed and bidirected ancestral graphs.

The four response probabilities, pairwise posterior, local log-pool and
elicitation objective follow Sections 4.1–4.3 of da Silva et al.
(Information Sciences, 2026, doi:10.1016/j.ins.2026.123816).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from math import exp, fsum, inf, isfinite, log
from typing import TypeAlias

from ._immutable import _ImmutableValue
from .ancestral import AncestralGraph
from .endpoint_marked import Mark
from .maximality import MaximalAncestralGraph


class AncestralExpertDomainError(ValueError):
    """Invalid candidate graphs, expert observations or probability weights."""


class AncestralRelation(str, Enum):
    """One of the four edge states for an ordered pair of vertices."""

    NONE = "none"
    FORWARD = "forward"
    REVERSE = "reverse"
    BIDIRECTED = "bidirected"


_RELATIONS = tuple(AncestralRelation)
_Pair: TypeAlias = tuple[str, str]
_Candidate: TypeAlias = AncestralGraph | MaximalAncestralGraph
_LogMasses: TypeAlias = dict[AncestralRelation, float]


def _unit_interval(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 <= value <= 1:
        raise AncestralExpertDomainError(f"{name} must be in [0, 1]")


def _require_pair(pair: _Pair) -> None:
    if (
        not isinstance(pair, tuple) or len(pair) != 2
        or any(not isinstance(node, str) or not node for node in pair)
        or pair[0] == pair[1]
    ):
        raise AncestralExpertDomainError("a query pair requires two distinct vertex labels")


@dataclass(frozen=True, slots=True)
class AncestralExpertFeedback(_ImmutableValue):
    """A report with known accuracy relative to the given vertex order."""

    pair: _Pair
    response: AncestralRelation
    accuracy: float

    def __post_init__(self) -> None:
        _require_pair(self.pair)
        if not isinstance(self.response, AncestralRelation):
            raise AncestralExpertDomainError("response must be an AncestralRelation")
        _unit_interval(self.accuracy, "accuracy")


@dataclass(frozen=True, slots=True)
class AncestralExpertQuery(_ImmutableValue):
    """A pair and its expected posterior relation entropy in nats."""

    pair: _Pair
    expected_entropy: float


def _log_weight(weight: float) -> float:
    if (
        isinstance(weight, bool) or not isinstance(weight, (int, float))
        or weight < 0 or (isinstance(weight, float) and not isfinite(weight))
    ):
        raise AncestralExpertDomainError("weights must be finite nonnegative numbers")
    return log(weight) if weight else -inf


def _log_masses(weights: Mapping[AncestralRelation, float]) -> _LogMasses:
    if any(not isinstance(relation, AncestralRelation) for relation in weights):
        raise AncestralExpertDomainError("probability keys must be AncestralRelation values")
    logs = {relation: _log_weight(weights.get(relation, 0.0)) for relation in _RELATIONS}
    if max(logs.values()) == -inf:
        raise AncestralExpertDomainError("weights have zero total mass")
    return logs


def _normalize(log_weights: Iterable[float]) -> tuple[float, ...]:
    values = tuple(log_weights)
    largest = max(values, default=-inf)
    if largest == -inf:
        raise AncestralExpertDomainError("observations or pooling have zero probability mass")
    scaled = tuple(exp(value - largest) for value in values)
    total = fsum(scaled)
    return tuple(value / total for value in scaled)


def _likelihood(truth: AncestralRelation, report: AncestralRelation, accuracy: float) -> float:
    return accuracy if truth is report else (1.0 - accuracy) / 3.0


def _updated_log_masses(
    prior: _LogMasses, report: AncestralRelation, accuracy: float,
) -> _LogMasses:
    return {
        truth: prior[truth] + _log_weight(_likelihood(truth, report, accuracy))
        for truth in _RELATIONS
    }


def ancestral_relation_posterior(
    prior: Mapping[AncestralRelation, float],
    feedback: Iterable[AncestralRelation],
    *,
    accuracy: float,
) -> dict[AncestralRelation, float]:
    """Update a single pair using independent reports with fixed accuracy.

    Prior entries are proportional weights. Omitted states have zero mass.
    Given the true state, each incorrect answer has probability
    `(1 - accuracy) / 3`. The result includes all four states.
    """
    _unit_interval(accuracy, "accuracy")
    masses = _log_masses(prior)
    for report in feedback:
        if not isinstance(report, AncestralRelation):
            raise AncestralExpertDomainError("response must be an AncestralRelation")
        masses = _updated_log_masses(masses, report, accuracy)
    return dict(zip(_RELATIONS, _normalize(masses.values()), strict=True))


def pool_ancestral_relation_probabilities(
    policy: Mapping[AncestralRelation, float],
    expert: Mapping[AncestralRelation, float],
    *,
    policy_weight: float,
) -> dict[AncestralRelation, float]:
    """Log-pool a policy and expert posterior conditional on one pair.

    The exponent of the expert posterior is `1 - policy_weight`. Zero policy
    mass marks an infeasible action and remains zero even if the policy
    exponent is zero. The caller supplies the policy's feasible support.
    """
    _unit_interval(policy_weight, "policy_weight")
    policy_logs = _log_masses(policy)
    expert_logs = _log_masses(expert)
    masses = []
    for state in _RELATIONS:
        policy_mass, expert_mass = policy_logs[state], expert_logs[state]
        if policy_mass == -inf:
            masses.append(-inf)
        elif policy_weight == 1:
            masses.append(policy_mass)
        else:
            masses.append(policy_weight * policy_mass + (1 - policy_weight) * expert_mass)
    return dict(zip(_RELATIONS, _normalize(masses), strict=True))


def _candidates_and_weights(
    candidates: Iterable[_Candidate], prior_weights: Iterable[float],
) -> tuple[tuple[_Candidate, ...], tuple[float, ...], dict[str, int]]:
    graphs = tuple(candidates)
    if not graphs:
        raise AncestralExpertDomainError("at least one candidate graph is required")
    if any(not isinstance(graph, (AncestralGraph, MaximalAncestralGraph)) for graph in graphs):
        raise AncestralExpertDomainError("candidates must be validated ancestral graphs")
    positions = {node: index for index, node in enumerate(graphs[0].topology.nodes)}
    for graph in graphs:
        if set(graph.topology.nodes) != positions.keys():
            raise AncestralExpertDomainError("all candidates must have the same vertex set")
        if any(left is right is Mark.TAIL for _, left, _, right in graph.topology.edges):
            raise AncestralExpertDomainError("expert feedback does not support undirected edges")
    masses = tuple(_log_weight(weight) for weight in prior_weights)
    if len(masses) != len(graphs) or max(masses, default=-inf) == -inf:
        raise AncestralExpertDomainError("prior weights must match the candidates and have positive mass")
    return graphs, masses, positions


def _pair_in_order(pair: _Pair, positions: Mapping[str, int]) -> _Pair:
    _require_pair(pair)
    left, right = pair
    if left not in positions or right not in positions:
        raise AncestralExpertDomainError(f"query pair contains an unknown vertex: {pair!r}")
    return pair if positions[left] < positions[right] else (right, left)


def _relation(graph: _Candidate, pair: _Pair) -> AncestralRelation:
    edge = graph.topology.edge(*pair)
    if edge is None:
        return AncestralRelation.NONE
    if edge == (Mark.TAIL, Mark.ARROW):
        return AncestralRelation.FORWARD
    if edge == (Mark.ARROW, Mark.TAIL):
        return AncestralRelation.REVERSE
    return AncestralRelation.BIDIRECTED


def _validate_feedback(
    feedback: Iterable[AncestralExpertFeedback], positions: Mapping[str, int],
) -> tuple[AncestralExpertFeedback, ...]:
    observations = tuple(feedback)
    for report in observations:
        if not isinstance(report, AncestralExpertFeedback):
            raise AncestralExpertDomainError("feedback must contain AncestralExpertFeedback records")
        _pair_in_order(report.pair, positions)
    return observations


def update_ancestral_graph_weights(
    candidates: Iterable[_Candidate],
    prior_weights: Iterable[float],
    feedback: Iterable[AncestralExpertFeedback],
) -> tuple[float, ...]:
    """Bayesian reweighting of supplied graphs under the four-state likelihood.

    Reports are conditionally independent given the candidate graph and their
    known accuracies. Output probabilities follow candidate order. This is a
    finite graph-prior model using the paper's response likelihood.
    """
    graphs, masses, positions = _candidates_and_weights(candidates, prior_weights)
    observations = _validate_feedback(feedback, positions)
    return _normalize(
        mass + sum(
            _log_weight(_likelihood(_relation(graph, item.pair), item.response, item.accuracy))
            for item in observations
        )
        for graph, mass in zip(graphs, masses, strict=True)
    )


def _pair_prior(graphs: tuple[_Candidate, ...], masses: tuple[float, ...], pair: _Pair) -> _LogMasses:
    by_relation: dict[AncestralRelation, list[float]] = {state: [] for state in _RELATIONS}
    for graph, mass in zip(graphs, masses, strict=True):
        if mass != -inf:
            by_relation[_relation(graph, pair)].append(mass)
    result = {}
    for state, weights in by_relation.items():
        largest = max(weights, default=-inf)
        result[state] = largest + log(fsum(exp(value - largest) for value in weights)) if weights else -inf
    return result


def _expected_entropy(prior: _LogMasses, current: _LogMasses, accuracy: float) -> float:
    weights = dict(zip(_RELATIONS, _normalize(prior.values()), strict=True))
    terms = []
    for report in _RELATIONS:
        predictive = fsum(weights[truth] * _likelihood(truth, report, accuracy) for truth in _RELATIONS)
        if predictive > 0:
            updated = _normalize(_updated_log_masses(current, report, accuracy).values())
            terms.append(-predictive * fsum(prob * log(prob) for prob in updated if prob))
    return fsum(terms)


def rank_ancestral_expert_queries(
    candidates: Iterable[_Candidate],
    prior_weights: Iterable[float],
    feedback: Iterable[AncestralExpertFeedback] = (),
    *,
    accuracy: float,
    pairs: Iterable[_Pair] | None = None,
) -> tuple[AncestralExpertQuery, ...]:
    """Rank pairs by the paper's expected posterior relation entropy.

    Candidate weights induce the pre-feedback pair priors. Only reports on a
    given pair update its relation posterior. Definition 4.2 averages over the
    next report under the original pair prior and its known accuracy. It ranks
    absolute expected entropy. A pair with no uncertainty can rank first.
    The default query set is every unordered pair of vertices. Results use
    the first graph's vertex order for each pair and for breaking ties.
    If the planning prior gives positive probability to a future report
    that is impossible with existing feedback, the objective is undefined
    and raises `AncestralExpertDomainError`.
    """
    _unit_interval(accuracy, "accuracy")
    graphs, masses, positions = _candidates_and_weights(candidates, prior_weights)
    observations = _validate_feedback(feedback, positions)
    queried = tuple(combinations(positions, 2)) if pairs is None else tuple(
        _pair_in_order(pair, positions) for pair in pairs
    )
    if len(set(queried)) != len(queried):
        raise AncestralExpertDomainError("query pairs must be distinct")

    report_map: dict[_Pair, list[tuple[AncestralRelation, float]]] = {}
    reverse = {
        AncestralRelation.FORWARD: AncestralRelation.REVERSE,
        AncestralRelation.REVERSE: AncestralRelation.FORWARD,
    }
    for item in observations:
        pair = _pair_in_order(item.pair, positions)
        response = item.response if item.pair == pair else reverse.get(item.response, item.response)
        report_map.setdefault(pair, []).append((response, item.accuracy))

    results = []
    for pair in queried:
        prior = _pair_prior(graphs, masses, pair)
        current = prior
        for response, reliability in report_map.get(pair, ()):
            current = _updated_log_masses(current, response, reliability)
        results.append(AncestralExpertQuery(pair, _expected_entropy(prior, current, accuracy)))
    return tuple(sorted(results, key=lambda item: (item.expected_entropy, *(positions[node] for node in item.pair))))
