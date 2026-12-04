"""Tian–Pearl observational kernel equality constraints."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from ._validation import normalize_nodes
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .errors import GraphValidationError, IdentificationDomainError
from .identification import (
    _ancestors_within,
    _district_within,
    _Kernel,
    _kernel_chain_factors,
    _product,
    _summation,
    _topological_order,
)
from .probability import Probability, ProbabilityExpression


class TianConstraintBudgetExceeded(RuntimeError):
    """The bounded search did not finish enumerating constraints."""


@dataclass(frozen=True, slots=True)
class TianFunctionalConstraint:
    """A kernel expression invariant in the listed free variables."""

    vertex: str
    stage: Literal["observational", "marginal", "district"]
    kernel_vertices: tuple[str, ...]
    invariant_in: tuple[str, ...]
    expression: ProbabilityExpression


def _order(
    graph: DirectedBidirectedGraph, order: Iterable[str] | None,
) -> tuple[str, ...]:
    if order is None:
        return _topological_order(graph)
    if isinstance(order, (str, bytes, bytearray, Mapping, Set)):
        raise IdentificationDomainError("order must be an ordered iterable of vertex labels")
    try:
        result = normalize_nodes(order)
    except GraphValidationError as error:
        raise IdentificationDomainError(str(error)) from error
    positions = {v: i for i, v in enumerate(result)}
    if positions.keys() != set(graph.nodes) or any(
        positions[a] >= positions[b] for a, b in graph.directed
    ):
        raise IdentificationDomainError("order must be a topological permutation of all vertices")
    return result


def enumerate_tian_constraints(
    graph: DAG | AcyclicDirectedBidirectedGraph, *,
    order: Iterable[str] | None = None, max_states: int = 100_000,
) -> tuple[TianFunctionalConstraint, ...]:
    """Apply Tian–Pearl §4.2 to a known graph and one topological order.

    Output expressions use the observational joint and assume positive
    denominators wherever evaluated. The budget counts tested descendant
    subsets across the search. Exhaustion raises without partial output.
    """
    if not isinstance(graph, (DAG, AcyclicDirectedBidirectedGraph)):
        raise IdentificationDomainError("Tian constraints require a validated DAG or ADMG")
    if type(max_states) is not int or max_states <= 0:
        raise IdentificationDomainError("max_states must be a positive integer")
    raw = graph.topology
    topological = _order(raw, order)
    parents = {v: raw.directed_parents(v) for v in topological}
    results: dict[TianFunctionalConstraint, None] = {}
    examined = 0

    def arguments(vertices: frozenset[str]) -> frozenset[str]:
        return vertices.union(*(parents[v] for v in vertices))

    def record(
        vertex: str, stage: Literal["observational", "marginal", "district"],
        vertices: tuple[str, ...], domain: frozenset[str],
        expression: ProbabilityExpression,
    ) -> None:
        extra = expression.free_variables & domain
        if extra:
            result = TianFunctionalConstraint(
                vertex, stage, vertices,
                tuple(v for v in topological if v in extra), expression,
            )
            results[result] = None

    for i, vertex in enumerate(topological):
        prefix = topological[:i + 1]
        district = _district_within(raw, vertex, frozenset(prefix))
        initial_nodes = tuple(v for v in prefix if v in district)
        factors = tuple(Probability(v, prefix[:j]) for j, v in enumerate(prefix) if v in district)
        record(vertex, "observational", (vertex,),
               frozenset(prefix) - arguments(district), factors[-1])
        pending = [(initial_nodes, _product(factors))]
        while pending:
            nodes, expression = pending.pop()
            members = frozenset(nodes)
            ancestors = _ancestors_within(raw, frozenset((vertex,)), members)
            available = tuple(v for v in nodes if v not in ancestors)
            for size in range(1, len(available) + 1):
                for removed in combinations(available, size):
                    examined += 1
                    if examined > max_states:
                        raise TianConstraintBudgetExceeded("Tian descendant-subset budget exhausted")
                    retained = members.difference(removed)
                    if _ancestors_within(raw, retained, members) != retained:
                        continue
                    retained_order = tuple(v for v in nodes if v in retained)
                    margin = _summation(removed, expression)
                    record(vertex, "marginal", retained_order,
                           arguments(members).difference(removed) - arguments(retained), margin)
                    child = _district_within(raw, vertex, retained)
                    if child == retained:
                        continue
                    chain = _kernel_chain_factors(_Kernel(retained_order, margin, None))
                    record(vertex, "district", (vertex,),
                           arguments(retained) - arguments(child), chain[-1])
                    child_nodes = tuple(v for v in retained_order if v in child)
                    child_factors = tuple(term for v, term in zip(retained_order, chain) if v in child)
                    pending.append((child_nodes, _product(child_factors)))
    return tuple(results)
