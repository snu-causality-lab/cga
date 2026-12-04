"""Finite full-law recovery for the missing-data graphs of Nabi et al. (2020)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import prod
from typing import TypeAlias

from ._immutable import _ImmutableValue
from ._validation import normalize_nodes
from .counterfactual import ValueLiteral
from .counterfactual_probability import (
    ValueConstant,
    ValueExpression,
    ValueIndex,
    ValueProbability,
    ValueProduct,
    ValueRatio,
    ValueSummation,
)
from .errors import GraphValidationError
from .missingness import MissingnessGraph, missing_data_full_law_obstructions
from .probability import Probability

ObservedCell: TypeAlias = tuple[str | None, ...]


class MissingDataSupportError(GraphValidationError):
    """Invalid observed proxy cells or unsupported complete-case support."""


class MissingDataBudgetExceeded(RuntimeError):
    """The specified number of candidate response patterns is too large."""


@dataclass(frozen=True, slots=True)
class NabiFullLawObstruction(_ImmutableValue):
    """A full-law nonidentification witness in the graph's model class."""

    paths: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True, slots=True)
class NabiFullLawFormula(_ImmutableValue):
    """A joint mass at a fixed response pattern, as an observable expression.

    In its leaves a partly observed substantive label denotes the measured
    proxy. Each such leaf fixes that proxy's indicator to the observed state.
    """

    graph: MissingnessGraph
    response_pattern: tuple[tuple[str, int], ...]
    indices: tuple[ValueIndex, ...]
    formula: ValueExpression

    @property
    def variables(self) -> tuple[str, ...]:
        """Column order for the exact table and completed cells."""
        return tuple(index.variable for index in self.indices)

    def evaluate(
        self,
        observed: Mapping[ObservedCell, int | Fraction],
        completed: tuple[str, ...],
    ) -> Fraction:
        """Evaluate this joint mass using an exact observed probability table.

        Use None precisely for missing entries of partially observed columns.
        Responses need no separate columns. The table may omit zero cells.
        """
        values = _observed_table(self.graph, self.indices, observed)
        if (
            not isinstance(completed, tuple)
            or len(completed) != len(self.indices)
            or any(value not in index.states for index, value in zip(self.indices, completed, strict=True))
        ):
            raise MissingDataSupportError("completed cell must give a legal value for every column")
        if completed not in values:
            return Fraction(0)
        return _evaluate(self.formula, values, completed, dict(self.graph.response_pairs), self.variables)


NabiFullLawResult: TypeAlias = NabiFullLawFormula | NabiFullLawObstruction


def _observed_table(
    graph: MissingnessGraph,
    indices: tuple[ValueIndex, ...],
    observed: Mapping[ObservedCell, int | Fraction],
) -> dict[ObservedCell, Fraction]:
    if not isinstance(observed, Mapping):
        raise MissingDataSupportError("observed data must map proxy cells to exact masses")
    partial = dict(graph.response_pairs)
    allowed = tuple(
        frozenset((*index.states, None)) if index.variable in partial else frozenset(index.states)
        for index in indices
    )
    positive: dict[ObservedCell, Fraction] = {}
    for cell, mass in observed.items():
        if not isinstance(cell, tuple) or len(cell) != len(indices):
            raise MissingDataSupportError("observed data must have one entry per substantive column")
        if any(value not in valid for value, valid in zip(cell, allowed, strict=True)):
            raise MissingDataSupportError("illegal observed value or missing fully observed column")
        if isinstance(mass, bool) or not isinstance(mass, (int, Fraction)) or mass < 0:
            raise MissingDataSupportError("observed masses must be nonnegative integers or Fractions")
        if mass:
            positive[cell] = Fraction(mass)
    if sum(positive.values()) != 1:
        raise MissingDataSupportError("observed probability masses must sum to one")

    groups: dict[tuple[bool, ...], set[ObservedCell]] = {}
    for cell in positive:
        groups.setdefault(tuple(value is None for value in cell), set()).add(cell)
    support = groups.get((False,) * len(indices), set())
    if not support or len(groups) != (1 << len(partial)) or any(
        seen != {
            tuple(None if missing else value for missing, value in zip(pattern, cell, strict=True))
            for cell in support
        }
        for pattern, seen in groups.items()
    ):
        raise MissingDataSupportError("observed support is incompatible with response positivity")

    partial_positions = tuple(i for i, index in enumerate(indices) if index.variable in partial)
    always_positions = tuple(i for i, index in enumerate(indices) if index.variable not in partial)
    strata: dict[ObservedCell, list[ObservedCell]] = {}
    for cell in support:
        strata.setdefault(tuple(cell[i] for i in always_positions), []).append(cell)
    for cells in strata.values():
        # On Cartesian fibers, changing one missing value at a time preserves
        # support. This lets coordinatewise ICIN remove all missing arguments.
        if len(cells) != prod(len({cell[i] for cell in cells}) for i in partial_positions):
            raise MissingDataSupportError(
                "complete-case support over partial columns must be Cartesian within each stratum"
            )
    return positive


def _proper_submasks(mask: int) -> Iterable[int]:
    part = (mask - 1) & mask
    while part:
        yield part
        part = (part - 1) & mask


def _evaluate(
    formula: ValueExpression,
    table: Mapping[ObservedCell, Fraction],
    completed: tuple[str, ...],
    responses: Mapping[str, str],
    columns: tuple[str, ...],
) -> Fraction:
    cache: dict[tuple[int, tuple[str, ...]], Fraction] = {}

    def visit(node: ValueExpression, cell: tuple[str, ...]) -> Fraction:
        key = (id(node), cell)
        if key in cache:
            return cache[key]
        if isinstance(node, ValueConstant):
            result = Fraction(node.value)
        elif isinstance(node, ValueProbability):
            bindings = {
                name: cell[value.identity] if isinstance(value, ValueIndex) else value.state
                for name, value in node.bindings
            }
            proxy: ObservedCell = tuple(bindings.get(name) for name in columns)
            if any((bindings.get(name) is not None) != (bindings[indicator] == "1")
                   for name, indicator in responses.items()):
                raise AssertionError("formula attempted to read an unobserved proxy")
            result = table.get(proxy, Fraction(0))
        elif isinstance(node, ValueProduct):
            result = Fraction(1)
            for factor in node.factors:
                result *= visit(factor, cell)
                if not result:
                    break
        elif isinstance(node, ValueRatio):
            denominator = visit(node.denominator, cell)
            if denominator <= 0:
                raise MissingDataSupportError("response positivity is needed for each formula denominator")
            result = visit(node.numerator, cell) / denominator
        elif isinstance(node, ValueSummation):
            result = Fraction(0)
            for states in product(*(index.states for index in node.indices)):
                bound = list(cell)
                for index, state in zip(node.indices, states, strict=True):
                    bound[index.identity] = state
                result += visit(node.body, tuple(bound))
        else:
            raise AssertionError("unexpected node in a full-law recovery formula")
        cache[key] = result
        return result

    return visit(formula, completed)


def nabi_full_law(
    graph: MissingnessGraph,
    *,
    state_spaces: Mapping[str, Iterable[str]],
    responses: Mapping[str, int],
    max_patterns: int = 1024,
) -> NabiFullLawResult:
    """Read a full-law recovery formula or colluding paths in a missing-data graph.

    Specify finite categorical alphabets for each substantive vertex and one
    binary value per response indicator. One denotes an observed proxy.
    The expression assumes response positivity and Cartesian support of the
    partial columns conditional on the always-observed values. Model
    compatibility with the graph is a caller premise.
    """
    if not isinstance(graph, MissingnessGraph):
        raise GraphValidationError("full-law recovery requires a MissingnessGraph")
    partial = dict(graph.response_pairs)
    indicators = frozenset(partial.values())
    variables = tuple(node for node in graph.topology.nodes if node not in indicators)
    if not isinstance(state_spaces, Mapping) or set(state_spaces) != set(variables):
        raise GraphValidationError("give a finite alphabet for every substantive column")
    if (
        not isinstance(responses, Mapping)
        or set(responses) != indicators
        or any(type(value) is not int or value not in (0, 1) for value in responses.values())
    ):
        raise GraphValidationError("give a binary integer value for every response indicator")
    if type(max_patterns) is not int or max_patterns < 1:
        raise GraphValidationError("max_patterns must be a positive integer")

    indices = []
    for position, variable in enumerate(variables):
        states = state_spaces[variable]
        if isinstance(states, str):
            raise GraphValidationError("substantive alphabets must be collections of state labels")
        alphabet = normalize_nodes(states)
        if len(alphabet) < 2:
            raise GraphValidationError("each substantive alphabet must declare at least two states")
        indices.append(ValueIndex(variable, alphabet, position))

    paths = missing_data_full_law_obstructions(graph)
    if paths:
        return NabiFullLawObstruction(tuple(paths.items()))
    if len(partial) >= max_patterns.bit_length():
        raise MissingDataBudgetExceeded("binary response patterns exceed max_patterns")

    pattern = tuple((r, responses[r]) for _, r in graph.response_pairs)
    formula = _pattern_expression(tuple(indices), graph.response_pairs, pattern)
    return NabiFullLawFormula(graph, pattern, tuple(indices), formula)


def _pattern_expression(
    indices: tuple[ValueIndex, ...],
    response_pairs: tuple[tuple[str, str], ...],
    pattern: tuple[tuple[str, int], ...],
) -> ValueExpression:
    masks = {name: 1 << position for position, (name, _) in enumerate(response_pairs)}
    requested = sum(1 << position for position, (_, value) in enumerate(pattern) if value == 0)

    def observed_mass(mask: int) -> ValueExpression:
        substantive = tuple((index.variable, index) for index in indices
                            if not masks.get(index.variable, 0) & mask)
        response = tuple((indicator, ValueLiteral(indicator, "0" if masks[name] & mask else "1"))
                         for name, indicator in response_pairs)
        names = tuple(name for name, _ in substantive) + tuple(name for name, _ in response)
        return ValueProbability(Probability(names), substantive + response) if names else ValueConstant(1)

    complete = observed_mass(0)
    if not requested:
        return complete

    # Lemma 2 gives ICIN. Use its multiplicative response-pattern form:
    # each pattern effect depends on the variables observable in that pattern.
    effects: dict[int, ValueExpression] = {}
    for mask in sorted((*_proper_submasks(requested), requested)):
        lower = ValueProduct((complete, *(effects[submask] for submask in _proper_submasks(mask))))
        summed = tuple(index for index in indices if masks.get(index.variable, 0) & mask)
        effects[mask] = ValueRatio(observed_mass(mask), ValueSummation(summed, lower))
    return ValueProduct((complete, effects[requested], *(effects[m] for m in _proper_submasks(requested))))
