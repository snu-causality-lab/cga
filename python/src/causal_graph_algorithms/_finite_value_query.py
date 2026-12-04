"""Categorical bindings shared by observational counterfactual formulas."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .counterfactual import CounterfactualDomainError, ValueLiteral
from .counterfactual_probability import (
    ValueBinding, ValueExpression, ValueIndex, ValueProduct, ValueSummation,
    _bind_probability_formula,
)
from .probability import ProbabilityExpression


def _assignments(values: Mapping[str, str], spaces: Mapping[str, tuple[str, ...]],
                 role: str) -> dict[str, ValueLiteral]:
    if not isinstance(values, Mapping) or not values or not values.keys() <= spaces.keys():
        raise CounterfactualDomainError(f"{role} must assign at least one known variable")
    return {v: _literal(v, values[v], spaces, role) for v in spaces if v in values}


def _literal(vertex: str, state: str, spaces: Mapping[str, tuple[str, ...]],
             role: str) -> ValueLiteral:
    literal = ValueLiteral(vertex, state)
    if vertex not in spaces or state not in spaces[vertex]:
        raise CounterfactualDomainError(f"{role} is outside the declared variable alphabet")
    return literal


def _compose_value_formula(
    factors: Sequence[tuple[ProbabilityExpression, Mapping[str, ValueLiteral]]],
    *, outcomes: Mapping[str, ValueLiteral], summed: tuple[str, ...],
    spaces: Mapping[str, tuple[str, ...]],
) -> ValueExpression:
    indices = tuple(ValueIndex(vertex, spaces[vertex], i) for i, vertex in enumerate(summed))
    values: dict[str, ValueBinding] = dict(outcomes)
    values.update((index.variable, index) for index in indices)
    outer = frozenset(indices)
    bound = tuple(_bind_probability_formula(
        formula, {**values, **assignments}, spaces, reserved_indices=indices, allowed_free_indices=outer,
    ) for formula, assignments in factors)
    body = bound[0] if len(bound) == 1 else ValueProduct(bound)
    return ValueSummation(indices, body) if indices else body
