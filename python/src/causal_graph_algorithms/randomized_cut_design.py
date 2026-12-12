"""Randomized perfect experiments followed by residual chordal coloring."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from random import Random

from .active_design import PerfectInterventionState
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .experimental_design import minimum_cpdag_intervention_targets
from .pdag import CPDAG


@dataclass(frozen=True, slots=True)
class RandomizedCutDesign:
    """Executed target sets in experiment order and the final intervention state."""

    targets: tuple[tuple[str, ...], ...]
    state: PerfectInterventionState


def randomized_cut_intervention_design(
    state: PerfectInterventionState,
    observe_cut: Callable[[tuple[str, ...]], Iterable[tuple[str, str]]],
    *,
    rng: Random | None = None,
) -> RandomizedCutDesign:
    """Run one half-probability cut, then color the remaining chordal lines.

    This implements the intervention steps in Hu–Li–Vetta (2014), §3.1.
    The supplied state tracks a bounded DAG class. Each call to the oracle
    returns the directions of all edges crossing the target cut. Optionally
    pass a seeded random generator to replay the first intervention.
    """
    if not isinstance(state, PerfectInterventionState):
        raise GraphValidationError("a randomized cut requires a perfect-intervention state")
    if not callable(observe_cut):
        raise GraphValidationError("supply a cut orientation oracle")
    if state.dag_count == 1:
        return RandomizedCutDesign((), state)

    random = Random() if rng is None else rng
    target = tuple(v for v in state.nodes if random.random() < 0.5)
    state = state.observe((target,), (observe_cut(target),))
    unresolved_graph = CPDAG.from_graph(EndpointMarkedGraph(
        nodes=state.nodes,
        edges=(
            edge for edge in state.essential_graph.topology.edges
            if edge[1] is edge[3] is Mark.TAIL
        ),
    ))
    residual = minimum_cpdag_intervention_targets(unresolved_graph)
    for extra in residual:
        state = state.observe((extra,), (observe_cut(extra),))
    return RandomizedCutDesign((target, *residual), state)
