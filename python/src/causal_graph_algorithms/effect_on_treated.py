"""Observational identification of a single-treatment effect on the treated."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import InitVar, dataclass
from typing import Literal, TypeAlias, final

from ._finite_value_query import _assignments, _compose_value_formula, _literal
from ._immutable import _ImmutableValue
from .counterfactual import CounterfactualDomainError, StateSpaces, ValueLiteral
from .counterfactual_identification import CounterfactualGraph, _arguments
from .counterfactual_probability import (
    ValueConstant, ValueDifference, ValueExpression, ValueRatio, _bind_probability_formula,
)
from .directed_bidirected import DirectedBidirectedGraph
from .identification import NonIdentifiedEffect, _product, _topological_order, identify_causal_effect
from .probability import Probability
from .subgraph import induced_subgraph


_TOKEN = object()
_ETTRoute = Literal["consistency", "no_ancestral_treatment", "logical", "district", "binary_treatment"]


@final
@dataclass(frozen=True, slots=True)
class ETTNonIdentificationWitness(_ImmutableValue):
    """Theorem 2's bidirected path in the ancestral subgraph."""
    bidirected_path: tuple[str, ...]
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("ETT witnesses are factory-created")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("ETTNonIdentificationWitness cannot be subclassed")


@final
@dataclass(frozen=True, slots=True)
class IdentifiedEffectOnTreated(_ImmutableValue):
    graph: CounterfactualGraph
    intervention: ValueLiteral
    observed_treatment: ValueLiteral
    outcomes: tuple[ValueLiteral, ...]
    state_spaces: StateSpaces
    formula: ValueExpression
    route: _ETTRoute
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("ETT results are factory-created")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("IdentifiedEffectOnTreated cannot be subclassed")


@final
@dataclass(frozen=True, slots=True)
class NonIdentifiedEffectOnTreated(_ImmutableValue):
    """Graph-level obstruction across causal models with unspecified alphabets."""
    graph: CounterfactualGraph
    intervention: ValueLiteral
    observed_treatment: ValueLiteral
    outcomes: tuple[ValueLiteral, ...]
    state_spaces: StateSpaces
    witness: ETTNonIdentificationWitness
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("ETT results are factory-created")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("NonIdentifiedEffectOnTreated cannot be subclassed")


EffectOnTreatedResult: TypeAlias = IdentifiedEffectOnTreated | NonIdentifiedEffectOnTreated


def _bidirected_path_to_child(graph: DirectedBidirectedGraph, treatment: str) -> tuple[str, ...]:
    children = frozenset(v for u, v in graph.directed if u == treatment)
    positions = {v: i for i, v in enumerate(graph.nodes)}
    previous: dict[str, str | None] = {treatment: None}
    pending = deque((treatment,))
    while pending:
        vertex = pending.popleft()
        if vertex in children:
            path = [vertex]
            parent = previous[vertex]
            while parent is not None:
                path.append(parent)
                parent = previous[parent]
            return tuple(reversed(path))
        for neighbor in sorted(graph.bidirected_neighbors(vertex) - previous.keys(), key=positions.__getitem__):
            previous[neighbor] = vertex
            pending.append(neighbor)
    return ()


def identify_effect_on_treated(
    graph: CounterfactualGraph, *, treatment: str, intervention_value: str,
    observed_value: str, outcomes: Mapping[str, str], state_spaces: Mapping[str, Iterable[str]],
) -> EffectOnTreatedResult:
    """Identify a concrete ``P(Y_x=y | X=x')`` using the positive observed joint.

    The district formula follows Shpitser and Pearl (2009), Theorem 2. For
    binary treatment, an identified ordinary effect also gives ETT by §4's
    partition identity. A negative records the graph-level obstruction only.
    """
    alphabets, _ = _arguments(graph, (), state_spaces, ())
    spaces = dict(alphabets)
    intervention = _literal(treatment, intervention_value, spaces, "intervention value")
    observed = _literal(treatment, observed_value, spaces, "observed treatment value")
    values = _assignments(outcomes, spaces, "outcomes")
    if treatment in values:
        raise CounterfactualDomainError("treatment and outcomes must be disjoint")
    active = {treatment: intervention}
    factual = {treatment: observed}
    outcome_labels = tuple(values)
    metadata = (graph, intervention, observed, tuple(values.values()), alphabets)
    if all(len(spaces[v]) == 1 for v in values):
        return IdentifiedEffectOnTreated(*metadata, ValueConstant(1), "logical", _token=_TOKEN)

    topology = graph.topology
    ancestors = topology.directed_ancestors_reflexive(outcome_labels)
    if intervention == observed or treatment not in ancestors:
        route: _ETTRoute = "consistency" if intervention == observed else "no_ancestral_treatment"
        probability = Probability(outcome_labels, conditioned_on=treatment)
        formula = _bind_probability_formula(probability, values | factual, spaces)
        return IdentifiedEffectOnTreated(*metadata, formula, route, _token=_TOKEN)

    ancestral_graph = induced_subgraph(topology, ancestors)
    path = _bidirected_path_to_child(ancestral_graph, treatment)
    denominator = _bind_probability_formula(Probability(treatment), factual, spaces)
    if path:
        if len(spaces[treatment]) == 2:
            ordinary = identify_causal_effect(graph, interventions=treatment, outcomes=outcome_labels)
            if not isinstance(ordinary, NonIdentifiedEffect):
                marginal = _bind_probability_formula(ordinary.formula, values | active, spaces)
                diagonal = _bind_probability_formula(Probability((*outcome_labels, treatment)),
                                                     values | active, spaces)
                formula = ValueRatio(ValueDifference(marginal, diagonal), denominator)
                return IdentifiedEffectOnTreated(*metadata, formula, "binary_treatment", _token=_TOKEN)
        witness = ETTNonIdentificationWitness(path, _token=_TOKEN)
        return NonIdentifiedEffectOnTreated(*metadata, witness, _token=_TOKEN)

    order = _topological_order(ancestral_graph)
    factors = []
    for district in ancestral_graph.districts():
        factor = _product(tuple(Probability(v, conditioned_on=order[:i])
                                for i, v in enumerate(order) if v in district))
        factors.append((factor, factual if treatment in district else active))
    summed = tuple(v for v in order if v not in values and v != treatment)
    joint = _compose_value_formula(factors, outcomes=values, summed=summed, spaces=spaces)
    return IdentifiedEffectOnTreated(*metadata, ValueRatio(joint, denominator), "district", _token=_TOKEN)
