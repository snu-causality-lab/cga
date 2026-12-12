"""Compatible PAG scores from posterior CI evidence (Ribeiro and Heider, 2026)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations
from math import comb, fsum
from numbers import Real
from typing import TypeAlias

from .conditional_independence import CIDomainError, CIScope, CIStatement
from .mag_listing import _constructive_mag
from .maximality import MaximalAncestralGraph
from .pag import ClosedPAG
from .separation import m_separated_sets
from .separator_search import SearchBudgetExceeded


_PAGView: TypeAlias = ClosedPAG | MaximalAncestralGraph


@dataclass(frozen=True, slots=True)
class DCFciScore:
    """Fréchet interval for a conjunction of graph-implied hypotheses."""

    lower: float
    upper: float
    hypothesis_count: int

    @property
    def point(self) -> float | None:
        """The probability when the interval collapses, or ``None``."""
        return self.lower if self.lower == self.upper else None


def _bounds(probabilities: list[float]) -> DCFciScore:
    if not probabilities:
        return DCFciScore(1.0, 1.0, 0)
    upper_index = min(range(len(probabilities)), key=probabilities.__getitem__)
    upper = probabilities[upper_index]
    # Separate the upper-bound term to preserve small point probabilities.
    failure_sum = fsum(1.0 - p for i, p in enumerate(probabilities) if i != upper_index)
    return DCFciScore(max(0.0, upper - failure_sum), upper, len(probabilities))


def _require_pag_view(graph: _PAGView) -> None:
    if not isinstance(graph, (ClosedPAG, MaximalAncestralGraph)):
        raise CIDomainError("dcFCI scores require a closed PAG or a maximal ancestral graph")


def _validate_statement(scope: CIScope, statement: CIStatement) -> CIStatement:
    scope.validate(statement)
    if len(statement.left) != 1 or len(statement.right) != 1:
        raise CIDomainError("dcFCI scores require pairwise CI statements")
    return statement


def _posteriors_in_scope(scope: CIScope, posteriors: Mapping[CIStatement, float]) -> dict[CIStatement, float]:
    if not isinstance(posteriors, Mapping):
        raise CIDomainError("dcFCI requires a mapping of CI statements to posterior probabilities")
    validated: dict[CIStatement, float] = {}
    for statement, value in posteriors.items():
        _validate_statement(scope, statement)
        if not isinstance(value, Real) or isinstance(value, bool) or not 0 <= value <= 1:
            raise CIDomainError("posterior probabilities must be finite real numbers in [0, 1]")
        validated[statement] = float(value)
    return validated


def _independence_probability(posteriors: Mapping[CIStatement, float], statement: CIStatement) -> float:
    try:
        return posteriors[statement]
    except KeyError as error:
        raise CIDomainError(f"missing posterior probability for {statement!r}") from error


def _separated(graph: MaximalAncestralGraph, statement: CIStatement) -> bool:
    return m_separated_sets(graph, statement.left, statement.right, statement.given)


def _check_budget(query_count: int, max_queries: int) -> None:
    if type(max_queries) is not int or max_queries < 0:
        raise CIDomainError("max_queries must be a nonnegative integer")
    if query_count > max_queries:
        raise SearchBudgetExceeded(f"dcFCI scoring exceeds max_queries={max_queries}")


def score_dc_fci_pag(
    graph: _PAGView,
    posteriors: Mapping[CIStatement, float],
    *,
    max_conditioning_size: int | None = None,
    max_queries: int = 100_000,
) -> DCFciScore:
    """Compute Definition 2's bounds for all pairwise relations up to the given size.

    Values are marginal posterior probabilities of independence given the
    data. Dependence has the complementary probability. A MAG is evaluated as
    a representative of its equivalence class. Every requested relation must
    have evidence. The default examines all conditioning sizes.
    """
    _require_pag_view(graph)
    nodes = graph.topology.nodes
    available = max(0, len(nodes) - 2)
    if max_conditioning_size is None:
        limit = available
    elif type(max_conditioning_size) is int and max_conditioning_size >= 0:
        limit = min(available, max_conditioning_size)
    else:
        raise CIDomainError("max_conditioning_size must be a nonnegative integer or None")
    query_count = comb(len(nodes), 2) * sum(comb(available, size) for size in range(limit + 1))
    _check_budget(query_count, max_queries)
    validated = _posteriors_in_scope(CIScope(nodes), posteriors)
    member = _constructive_mag(graph) if isinstance(graph, ClosedPAG) else graph
    probabilities = []
    for left, right in combinations(nodes, 2):
        pool = tuple(vertex for vertex in nodes if vertex not in (left, right))
        for size in range(limit + 1):
            for given in combinations(pool, size):
                statement = CIStatement(left, right, given)
                p = _independence_probability(validated, statement)
                probabilities.append(p if _separated(member, statement) else 1.0 - p)
    return _bounds(probabilities)


def rank_dc_fci_candidates(
    candidates: Mapping[str, _PAGView],
    posteriors: Mapping[CIStatement, float],
    *,
    relevant_statements: Iterable[CIStatement] | None = None,
    max_queries: int = 100_000,
) -> tuple[tuple[str, DCFciScore], ...]:
    """Rank graph candidates by upper bound on their disagreement hypotheses.

    The supplied pairwise relations are the pool for comparison in §IV-B.
    By default the pool is the set of supplied posterior keys. Keep only the
    relations whose m-separation status differs among candidates. The scores
    use the supplied marginals given the data. Their identification with the
    conditional score in Eq. (7) needs the paper's certainty premise for the
    common hypotheses, or marginals already conditioned on those hypotheses.
    Equal upper bounds preserve the input order, and intervals may overlap.
    """
    if not isinstance(candidates, Mapping) or not candidates:
        raise CIDomainError("dcFCI ranking requires a nonempty mapping of candidate names to graphs")
    for name, graph in candidates.items():
        if not isinstance(name, str) or not name:
            raise CIDomainError("candidate names must be nonempty strings")
        _require_pag_view(graph)
    nodes = next(iter(candidates.values())).topology.nodes
    universe = set(nodes)
    if any(set(graph.topology.nodes) != universe for graph in candidates.values()):
        raise CIDomainError("dcFCI candidates must have the same vertices")
    scope = CIScope(nodes)
    validated = _posteriors_in_scope(scope, posteriors)
    if relevant_statements is None:
        statements = tuple(validated)
    else:
        statements = tuple(dict.fromkeys(_validate_statement(scope, statement) for statement in relevant_statements))
    _check_budget(len(candidates) * len(statements), max_queries)
    members = {name: _constructive_mag(graph) if isinstance(graph, ClosedPAG) else graph
               for name, graph in candidates.items()}
    probabilities: dict[str, list[float]] = {name: [] for name in members}
    for statement in statements:
        separated = {name: _separated(member, statement) for name, member in members.items()}
        if all(separated.values()) or not any(separated.values()):
            continue
        p = _independence_probability(validated, statement)
        for name, independent in separated.items():
            probabilities[name].append(p if independent else 1.0 - p)
    results = [(name, _bounds(probs)) for name, probs in probabilities.items()]
    return tuple(sorted(results, key=lambda result: result[1].upper, reverse=True))
