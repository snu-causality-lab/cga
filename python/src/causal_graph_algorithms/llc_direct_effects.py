"""Exact direct-effect equations for canonical linear interventions."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from ._validation import node_positions, normalize_nodes, normalize_seeds
from .errors import GraphValidationError


@dataclass(frozen=True, slots=True)
class LLCExperiment:
    """Intervened vertices and every target-to-passive experimental effect."""

    targets: tuple[str, ...]
    effects: Mapping[tuple[str, str], int | Fraction]


@dataclass(frozen=True, slots=True)
class LLCDirectEffects:
    """Fixed (cause, effect, coefficient) triples and unfixed ordered pairs."""

    coefficients: tuple[tuple[str, str, Fraction], ...]
    unresolved: tuple[tuple[str, str], ...]


def _fixed_columns(rows: list[list[Fraction]], width: int) -> dict[int, Fraction]:
    """Gauss–Jordan elimination, reporting only coordinates fixed across solutions."""
    pivots: list[int] = []
    for col in range(width):
        rank = len(pivots)
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        normalizer = rows[rank][col]
        rows[rank] = [entry / normalizer for entry in rows[rank]]
        for i, row in enumerate(rows):
            if i != rank and row[col]:
                factor = row[col]
                rows[i] = [a - factor * b for a, b in zip(row, rows[rank], strict=True)]
        pivots.append(col)
    if any(row[-1] for row in rows[len(pivots):]):
        raise GraphValidationError("experimental effects give inconsistent LLC equations")
    free_columns = set(range(width)).difference(pivots)
    return {
        col: row[-1] for col, row in zip(pivots, rows[:len(pivots)], strict=True)
        if not any(row[free] for free in free_columns)
    }


def solve_llc_direct_effects(
    nodes: Iterable[str], experiments: Iterable[LLCExperiment],
) -> LLCDirectEffects:
    """Solve LLC's direct-effect equations for exact population inputs.

    Hyttinen–Eberhardt–Hoyer (2012), §4.1, Eqs. (16)–(22). Each canonical
    experiment measures every listed vertex and supplies all effects from
    its targets to its passive vertices. The structural interpretation
    assumes a common weakly stable canonical linear model with randomized
    interventions independent of the disturbances. This function checks
    the linear systems and reports their fixed coordinates.
    """
    labels = normalize_nodes(nodes)
    positions = node_positions(labels)
    predictors = {outcome: tuple(v for v in labels if v != outcome) for outcome in labels}
    blocks: dict[str, list[list[Fraction]]] = {outcome: [] for outcome in labels}
    for experiment in experiments:
        if not isinstance(experiment, LLCExperiment):
            raise GraphValidationError("supply LLC experiment records")
        targets = normalize_seeds(positions, experiment.targets)
        passive = tuple(v for v in labels if v not in targets)
        keys = {(a, b) for a in targets for b in passive}
        if not isinstance(experiment.effects, Mapping) or experiment.effects.keys() != keys:
            raise GraphValidationError("supply exactly the effects from each target to each passive vertex")
        effects: dict[tuple[str, str], Fraction] = {}
        for edge, effect in experiment.effects.items():
            if type(effect) not in (int, Fraction):
                raise GraphValidationError("experimental effects must be exact integers or fractions")
            effects[edge] = Fraction(effect)
        for outcome in passive:
            for target in labels:
                if target in targets:
                    # The Eq. (16) sum uses the passive vertices, as in Eqs. (19)–(22).
                    row = [
                        Fraction(cause == target) if cause in targets else effects[target, cause]
                        for cause in predictors[outcome]
                    ]
                    blocks[outcome].append([*row, effects[target, outcome]])

    coefficients = []
    unresolved = []
    for outcome, sources in predictors.items():
        values = _fixed_columns(blocks[outcome], len(sources))
        for col, source in enumerate(sources):
            if col in values:
                coefficients.append((source, outcome, values[col]))
            else:
                unresolved.append((source, outcome))
    return LLCDirectEffects(tuple(coefficients), tuple(unresolved))
