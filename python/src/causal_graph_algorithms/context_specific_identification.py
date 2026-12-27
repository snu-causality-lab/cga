"""Separate-context identification for observed root controls.

Implements Mokhtarian et al. (AISTATS 2022), Algorithm 1 as a sufficient
procedure. The OCS counterexample to Theorem 1's necessity shows why an
unidentified context is reported as failure of this procedure.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import InitVar, dataclass
from itertools import product
from math import prod
from typing import TypeAlias, final

from ._immutable import _ImmutableValue
from ._validation import node_positions, normalize_pair, normalize_seeds
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .errors import GraphValidationError, IdentificationDomainError
from .identification import HedgeWitness, NonIdentifiedEffect, identify_causal_effect
from .probability import Probability, ProbabilityExpression, Product, Ratio, Summation
from .projection import latent_projection
from .separator_search import SearchBudgetExceeded

_Value: TypeAlias = str | int
_Edge: TypeAlias = tuple[str, str]
_Assignment: TypeAlias = tuple[tuple[str, _Value], ...]
_TOKEN = object()


@final
@dataclass(frozen=True, slots=True)
class ContextSpecificBranch(_ImmutableValue):
    """A formula with fixed control conditions and weight P(assignment)."""

    assignment: _Assignment
    formula: ProbabilityExpression
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("context-specific branches are factory-created")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("ContextSpecificBranch cannot be subclassed")


@final
@dataclass(frozen=True, slots=True)
class ContextSpecificEffect(_ImmutableValue):
    """The effect is the sum of the branch formulas weighted by P(assignment).

    With no controls there is one branch, whose empty assignment has weight 1.
    """

    outcomes: tuple[str, ...]
    interventions: tuple[str, ...]
    branches: tuple[ContextSpecificBranch, ...]
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("context-specific effects are factory-created")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("ContextSpecificEffect cannot be subclassed")


@final
@dataclass(frozen=True, slots=True)
class ContextSpecificIdentificationNotEstablished(_ImmutableValue):
    """Separate-context ID failed; the hedge concerns only its context graph."""

    assignment: _Assignment
    witness: HedgeWitness
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("context-specific results are factory-created")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("ContextSpecificIdentificationNotEstablished cannot be subclassed")


ContextSpecificIdentificationResult: TypeAlias = (
    ContextSpecificEffect | ContextSpecificIdentificationNotEstablished
)


def _valid_control_value(value: object) -> bool:
    return type(value) is int or (
        type(value) is str and bool(value)
        and not any(0xD800 <= ord(character) <= 0xDFFF for character in value)
    )


def _standalone_formula(
    formula: ProbabilityExpression, assignment: _Assignment,
) -> ProbabilityExpression:
    """Interpret the conditional joint's symbolic factors in the observed joint."""
    if not assignment:
        return formula
    controls = tuple(control for control, _ in assignment)
    fixed_values = dict(assignment)
    results: dict[int, ProbabilityExpression] = {}
    pending: list[tuple[ProbabilityExpression, bool]] = [(formula, False)]
    while pending:
        term, expanded = pending.pop()
        if id(term) in results:
            continue
        if isinstance(term, Probability):
            if term.interventions or term.conditioned_values:
                raise AssertionError("ordinary ID must use unfixed observational atoms")
            results[id(term)] = Probability(
                term.variables,
                conditioned_on=(*term.conditioned_on, *controls),
                conditioned_values=fixed_values,
            )
        elif isinstance(term, Product):
            if expanded:
                results[id(term)] = Product(tuple(results[id(factor)] for factor in term.factors))
            else:
                pending.append((term, True))
                pending.extend((factor, False) for factor in term.factors)
        elif isinstance(term, Summation):
            if expanded:
                results[id(term)] = Summation(term.variables, results[id(term.body)])
            else:
                pending.extend(((term, True), (term.body, False)))
        elif expanded:
            results[id(term)] = Ratio(results[id(term.numerator)], results[id(term.denominator)])
        else:
            pending.extend(((term, True), (term.numerator, False), (term.denominator, False)))
    return results[id(formula)]


def identify_context_specific_causal_effect(
    graph: DAG,
    *,
    observed: str | Iterable[str],
    control_domains: Mapping[str, Sequence[_Value]],
    edge_labels: Mapping[tuple[_Value, ...], Iterable[_Edge]],
    outcomes: str | Iterable[str],
    interventions: str | Iterable[str] = (),
    max_contexts: int = 10_000,
) -> ContextSpecificIdentificationResult:
    """Identify a discrete effect with given context-specific edge deletions.

    Supply the DAG including latent vertices, the observed vertices, and the
    complete finite domain of each observed root control. Edges in
    ``edge_labels[values]`` are absent from the structural functions in that
    context. A tuple of values follows the insertion order of ``control_domains``.
    Missing label entries declare no additional deletions.

    A labelled edge is removed for every assignment that agrees on the child's
    control parents, including all assignments when there are no such parents.
    This implements regularization and maximalization. ID then uses the latent
    projection of each context DAG onto the non-control observed variables.

    Under the paper's positive observed joint assumption the returned branch
    formulas are weighted by the observational probabilities of their fixed
    assignments. If one context has a hedge, the routine cannot derive a
    formula by separate identification of each context. The hedge gives no
    negative identification conclusion for the full labelled graph.
    """
    if not isinstance(graph, DAG):
        raise IdentificationDomainError("context-specific identification requires a DAG")
    if type(max_contexts) is not int or max_contexts < 1:
        raise IdentificationDomainError("max_contexts must be a positive integer")
    if not isinstance(control_domains, Mapping) or not isinstance(edge_labels, Mapping):
        raise IdentificationDomainError("control_domains and edge_labels must be mappings")

    topology = graph.topology
    positions = node_positions(topology.nodes)
    controls = tuple(control_domains)
    try:
        measured = normalize_seeds(positions, observed)
        control_set = normalize_seeds(positions, controls)
        x = normalize_seeds(positions, interventions)
        y = normalize_seeds(positions, outcomes)
    except GraphValidationError as error:
        raise IdentificationDomainError(str(error)) from error
    if not control_set <= measured or any(child in control_set for _, child in topology.directed):
        raise IdentificationDomainError("controls must be observed roots")
    if x & y or not (x | y) <= measured - control_set:
        raise IdentificationDomainError("query sets must be disjoint observed non-control vertices")

    alphabets: list[tuple[_Value, ...]] = []
    for control in controls:
        domain = control_domains[control]
        if not isinstance(domain, Sequence) or isinstance(domain, (str, bytes)):
            raise IdentificationDomainError("each control requires an ordered domain of values")
        alphabet = tuple(domain)
        if not alphabet or not all(map(_valid_control_value, alphabet)):
            raise IdentificationDomainError("control domains need nonempty strings or integer values")
        if len(set(alphabet)) != len(alphabet):
            raise IdentificationDomainError("control values must be distinct within each domain")
        alphabets.append(alphabet)

    edges = set(topology.directed)
    control_positions = {node: index for index, node in enumerate(controls)}
    parent_columns: dict[str, list[int]] = {node: [] for node in topology.nodes}
    for parent, child in topology.directed:
        if parent in control_positions:
            parent_columns[child].append(control_positions[parent])
    declared_values = tuple(frozenset(alphabet) for alphabet in alphabets)
    deletions: dict[_Edge, set[tuple[_Value, ...]]] = {}
    for values, labelled_edges in edge_labels.items():
        if (
            not isinstance(values, tuple)
            or len(values) != len(controls)
            or not all(
                _valid_control_value(value) and value in allowed
                for value, allowed in zip(values, declared_values, strict=True)
            )
        ):
            raise IdentificationDomainError("label assignments must use the declared control domains")
        try:
            for labelled_edge in labelled_edges:
                edge = normalize_pair(labelled_edge, positions, relation="labelled")
                if edge not in edges:
                    raise IdentificationDomainError("labels must name existing directed graph edges")
                if any(node in control_set for node in edge):
                    raise IdentificationDomainError("labelled edges must exclude control vertices")
                pattern = tuple(values[index] for index in parent_columns[edge[1]])
                deletions.setdefault(edge, set()).add(pattern)
        except (GraphValidationError, TypeError) as error:
            raise IdentificationDomainError("labels must be iterables of directed graph edges") from error

    context_count = prod(map(len, alphabets))
    if context_count > max_contexts:
        raise SearchBudgetExceeded(f"control domains exceed max_contexts={max_contexts}")
    context_nodes = tuple(node for node in topology.nodes if node not in control_set)
    observed_nodes = tuple(node for node in context_nodes if node in measured)
    query_x = tuple(node for node in observed_nodes if node in x)
    query_y = tuple(node for node in observed_nodes if node in y)
    context_edges = tuple(edge for edge in topology.directed if edge[0] not in control_set)
    branches: list[ContextSpecificBranch] = []
    for values in product(*alphabets):
        remaining = tuple(
            edge for edge in context_edges if edge not in deletions or
            tuple(values[index] for index in parent_columns[edge[1]]) not in deletions[edge]
        )
        context_graph = DAG.from_graph(DirectedBidirectedGraph(
            nodes=context_nodes, directed=remaining,
        ))
        projected = latent_projection(context_graph, observed_nodes)
        result = identify_causal_effect(projected, outcomes=query_y, interventions=query_x)
        assignment = tuple(zip(controls, values, strict=True))
        if isinstance(result, NonIdentifiedEffect):
            return ContextSpecificIdentificationNotEstablished(
                assignment, result.witness, _token=_TOKEN,
            )
        branches.append(ContextSpecificBranch(
            assignment, _standalone_formula(result.formula, assignment), _token=_TOKEN,
        ))
    return ContextSpecificEffect(query_y, query_x, tuple(branches), _token=_TOKEN)
