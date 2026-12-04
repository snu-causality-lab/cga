"""Observational identification of path-specific effects in a known DAG or ADMG."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import InitVar, dataclass
from typing import Literal, TypeAlias, final

from ._finite_value_query import _assignments, _compose_value_formula
from ._immutable import _ImmutableValue
from .counterfactual import CounterfactualDomainError, StateSpaces, ValueLiteral
from .counterfactual_identification import CounterfactualGraph, _arguments
from .counterfactual_probability import ValueConstant, ValueExpression
from .errors import GraphValidationError, IdentificationDomainError
from .identification import HedgeWitness, NonIdentifiedEffect, identify_causal_effect
from .recanting_district import RecantingDistrictWitness, find_recanting_district
from .subgraph import induced_subgraph


_TOKEN = object()


@final
@dataclass(frozen=True, slots=True)
class IdentifiedPathSpecificEffect(_ImmutableValue):
    graph: CounterfactualGraph
    active: tuple[ValueLiteral, ...]
    baseline: tuple[ValueLiteral, ...]
    outcomes: tuple[ValueLiteral, ...]
    selected_paths: tuple[tuple[str, ...], ...]
    state_spaces: StateSpaces
    formula: ValueExpression
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("path-specific identification results are factory-created")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("IdentifiedPathSpecificEffect cannot be subclassed")


@final
@dataclass(frozen=True, slots=True)
class NonIdentifiedPathSpecificEffect(_ImmutableValue):
    """A graph-level obstruction for the recursive structural causal model."""
    graph: CounterfactualGraph
    active: tuple[ValueLiteral, ...]
    baseline: tuple[ValueLiteral, ...]
    outcomes: tuple[ValueLiteral, ...]
    selected_paths: tuple[tuple[str, ...], ...]
    state_spaces: StateSpaces
    witness: RecantingDistrictWitness | HedgeWitness
    reason: Literal["recanting_district", "total_effect_nonidentified"]
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("path-specific identification results are factory-created")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("NonIdentifiedPathSpecificEffect cannot be subclassed")


PathSpecificEffectResult: TypeAlias = IdentifiedPathSpecificEffect | NonIdentifiedPathSpecificEffect


def identify_path_specific_effect(
    graph: CounterfactualGraph, *, active: Mapping[str, str], baseline: Mapping[str, str],
    outcomes: Mapping[str, str], selected_paths: Iterable[Sequence[str]],
    state_spaces: Mapping[str, Iterable[str]],
) -> PathSpecificEffectResult:
    """Identify the joint response under Shpitser (2013), Theorems 3–4.

    Each selected proper path receives the active value of its treatment.
    Each other proper path receives the baseline value. The observational
    formula uses finite alphabets and positivity. The two failure reasons
    report graph-level obstructions rather than fixed-alphabet decisions.
    """
    alphabets, _ = _arguments(graph, (), state_spaces, ())
    spaces = dict(alphabets)
    on = _assignments(active, spaces, "active settings")
    off = _assignments(baseline, spaces, "baseline settings")
    values = _assignments(outcomes, spaces, "outcomes")
    if on.keys() != off.keys() or on.keys() & values.keys():
        raise CounterfactualDomainError("active and baseline must assign the same disjoint treatments")

    treatments = tuple(on)
    outcome_labels = tuple(values)
    try:
        raw_paths = tuple(selected_paths)
        witness = find_recanting_district(graph, interventions=treatments, outcomes=outcome_labels,
                                         selected_paths=raw_paths)
    except (GraphValidationError, IdentificationDomainError, TypeError) as error:
        raise CounterfactualDomainError(str(error)) from error
    positions = {v: i for i, v in enumerate(spaces)}
    paths = tuple(sorted({tuple(path) for path in raw_paths},
                         key=lambda path: tuple(positions[v] for v in path)))
    metadata = (graph, tuple(on.values()), tuple(off.values()), tuple(values.values()), paths, alphabets)
    if all(len(spaces[v]) == 1 for v in values):
        return IdentifiedPathSpecificEffect(*metadata, ValueConstant(1), _token=_TOKEN)

    if witness is not None and on[witness.treatment] == off[witness.treatment]:
        # The paths of a treatment with equal settings supply a common value.
        witness = find_recanting_district(
            graph, interventions=treatments, outcomes=outcome_labels,
            selected_paths=(path for path in paths if on[path[0]] != off[path[0]]),
        )
    if witness is not None:
        return NonIdentifiedPathSpecificEffect(*metadata, witness, "recanting_district", _token=_TOKEN)

    total = identify_causal_effect(graph, interventions=treatments, outcomes=outcome_labels)
    if isinstance(total, NonIdentifiedEffect):
        return NonIdentifiedPathSpecificEffect(*metadata, total.witness, "total_effect_nonidentified",
                                               _token=_TOKEN)

    topology = graph.topology
    untreated = induced_subgraph(topology, spaces.keys() - on.keys())
    ancestors = untreated.directed_ancestors_reflexive(outcome_labels)
    region = induced_subgraph(untreated, ancestors)
    selected_edges = {(path[0], path[1]) for path in paths}
    factors = []
    for district in region.districts():
        parents = frozenset(u for u, v in topology.directed if v in district and u not in district)
        factor = identify_causal_effect(graph, interventions=parents, outcomes=district)
        if isinstance(factor, NonIdentifiedEffect):
            raise RuntimeError("an identified total effect has an unidentified ancestral district factor")
        active_treatments = {u for u, v in selected_edges if v in district}
        assignments = {v: on[v] if v in active_treatments else off[v] for v in treatments}
        factors.append((factor.formula, assignments))
    summed = tuple(v for v in region.nodes if v not in values)
    formula = _compose_value_formula(factors, outcomes=values, summed=summed, spaces=spaces)
    return IdentifiedPathSpecificEffect(*metadata, formula, _token=_TOKEN)
