"""Binary counterfactual event reduction under ordered monotone responses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class MonotoneResponseTerm:
    """One signed binary response constraint in an ordered assignment."""

    coefficient: Literal[-1, 1]
    assignment: Literal["lower", "upper"]
    response: bool


def reduce_monotone_binary_pair(
    lower_value: bool,
    upper_value: bool,
    *,
    difference_value: bool = True,
) -> tuple[MonotoneResponseTerm, ...]:
    """Expand the binary pair of Lemma 2 in Maiti et al. (2025).

    The assignments share values at the nonmonotone parents and are
    ordered componentwise at the positive monotone parents. Each term
    carries the same additional counterfactual event as the input pair.
    For the increasing response pair, "difference_value" chooses the
    response in both terms of Eq. (11) or Eq. (12). The empty tuple
    represents an impossible event.
    """
    if not all(isinstance(value, bool) for value in (lower_value, upper_value, difference_value)):
        raise ValueError("binary response values must be booleans")
    if lower_value == upper_value:
        return (MonotoneResponseTerm(1, "lower" if lower_value else "upper", lower_value),)
    if lower_value:
        return ()
    if difference_value:
        return MonotoneResponseTerm(1, "upper", True), MonotoneResponseTerm(-1, "lower", True)
    return MonotoneResponseTerm(1, "lower", False), MonotoneResponseTerm(-1, "upper", False)
