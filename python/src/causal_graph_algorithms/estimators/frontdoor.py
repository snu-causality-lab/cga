"""Empirical plug-in estimation for the discrete front-door functional."""

from collections.abc import Iterable, Mapping
from fractions import Fraction
from math import inf, isfinite
from numbers import Integral, Real


class FrontdoorSupportError(ValueError):
    """The observations omit a treatment or cell needed by the query."""


_Level = str | int | Real


def _level(value: object, role: str) -> _Level:
    if isinstance(value, str):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real) and value == value and value not in (-inf, inf):
        return value
    raise ValueError(f"{role} requires string labels or finite real levels")


def _outcome(value: object, column: str) -> float:
    message = f"column {column!r} requires finite real outcomes"
    if not isinstance(value, Real):
        raise ValueError(message)
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not isfinite(result):
        raise ValueError(message)
    return result


def estimate_frontdoor_mean(
    data: Mapping[str, Iterable[object]],
    *,
    treatment: str,
    mediators: str | Iterable[str],
    outcome: str,
    intervention: object,
) -> float:
    """Estimate E[Y | do(A=a)] using a supplied front-door mediator set.

    Use aligned columns with discrete treatment and mediator levels and a
    finite real outcome. Multiple mediators are grouped by their joint level.
    The caller supplies the front-door criterion and population support
    assumptions. Raise FrontdoorSupportError for an unobserved intervention
    level or a missing outcome cell needed to evaluate the plug-in formula.
    """
    mediator_columns = (mediators,) if isinstance(mediators, str) else tuple(mediators)
    names = (treatment, *mediator_columns, outcome)
    if (
        not mediator_columns
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("use distinct columns with nonempty names and at least one mediator")
    target = _level(intervention, "intervention")
    try:
        columns = tuple(data[name] for name in names)
    except KeyError as error:
        raise ValueError(f"missing column {error.args[0]!r}") from error
    if any(isinstance(column, (str, bytes, bytearray)) for column in columns):
        raise ValueError("columns must be iterables of values")

    cells: dict[_Level, dict[tuple[_Level, ...], list[float]]] = {}
    for row in zip(*columns, strict=True):
        level = _level(row[0], f"column {treatment!r}")
        profile = tuple(
            _level(value, f"column {name!r}")
            for name, value in zip(mediator_columns, row[1:-1])
        )
        cells.setdefault(level, {}).setdefault(profile, []).append(_outcome(row[-1], outcome))
    if not cells:
        raise ValueError("data must contain at least one row")
    if target not in cells:
        raise FrontdoorSupportError(f"intervention level {target!r} was not observed")

    counts = {level: sum(map(len, profiles.values())) for level, profiles in cells.items()}
    total = sum(counts.values())
    weighted_sum = Fraction()
    for profile, target_outcomes in cells[target].items():
        for level, profiles in cells.items():
            outcomes = profiles.get(profile)
            if outcomes is None:
                raise FrontdoorSupportError(
                    f"no outcomes for mediator profile {profile!r} at treatment level {level!r}"
                )
            cell_sum = sum(map(Fraction, outcomes), Fraction())
            weighted_sum += cell_sum * counts[level] * len(target_outcomes) / len(outcomes)
    return float(weighted_sum / (total * counts[target]))
