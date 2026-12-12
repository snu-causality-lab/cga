"""Entropy-based batch design over perfect intervention outcomes."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, log

from ._validation import node_positions, normalize_seeds
from .active_design import PerfectInterventionState, _entropy_product
from .bounded_intervention_design import _validate_target_size, bounded_separating_system
from .errors import GraphValidationError


@dataclass(frozen=True, slots=True)
class EntropyInterventionDesign:
    """Size-limited experiments and their joint outcome entropy in nats."""

    targets: tuple[tuple[str, ...], ...]
    entropy: float


def greedy_entropy_intervention_design(
    state: PerfectInterventionState, *, budget: int, max_target_size: int,
    candidate_targets: Iterable[str | Iterable[str]] | None = None,
) -> EntropyInterventionDesign:
    """Select up to budget experiments with exact outcome block counts.

    Applies the Separating System Greedy selection rule of Sussex, Uhler,
    and Krause (2021) to the infinite-sample information objective with
    a uniform prior on the current DAG class. By default use a bounded
    separating system. A supplied candidate pool can restrict the search.
    Ties follow the pool order.
    """
    if not isinstance(state, PerfectInterventionState):
        raise GraphValidationError("entropy design requires a perfect intervention state")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise GraphValidationError("budget must be a nonnegative integer")
    _validate_target_size(max_target_size)
    if candidate_targets is None:
        pool = bounded_separating_system(state.nodes, max_target_size=max_target_size)
    else:
        if isinstance(candidate_targets, (str, bytes)):
            raise GraphValidationError("candidate_targets must be a collection of experiments")
        positions = node_positions(state.nodes)
        normalized = [normalize_seeds(positions, target) for target in candidate_targets]
        if any(not target or len(target) > max_target_size for target in normalized):
            raise GraphValidationError("each candidate experiment must have one to max_target_size targets")
        pool = tuple(tuple(node for node in state.nodes if node in target) for target in normalized)
    remaining = list(dict.fromkeys(pool))
    selected: list[tuple[str, ...]] = []
    counts: tuple[int, ...] = (state.dag_count,)

    def outcome_counts(target: tuple[str, ...]) -> tuple[int, ...]:
        return tuple(map(len, state._groups((*selected, target)).values()))

    for _ in range(min(budget, len(remaining))):
        # With a fixed total, entropy is maximized by minimizing the
        # product of block size to its own power. Compare integers for ties.
        options = [(target, outcome_counts(target)) for target in remaining]
        winner, counts = min(options, key=lambda option: _entropy_product(option[1]))
        selected.append(winner)
        remaining.remove(winner)
    entropy = -fsum((size / state.dag_count) * log(size / state.dag_count) for size in counts)
    return EntropyInterventionDesign(tuple(selected), entropy)
