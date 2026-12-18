"""Ancestral source pruning and checked do-calculus kernel derivations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ._validation import node_positions, normalize_seeds
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .errors import IdentificationDomainError
from .probability import Probability, ProbabilityExpression, Product, Ratio, Summation
from .separation import m_separated_sets
from .subgraph import induced_subgraph

Graph = DAG | AcyclicDirectedBidirectedGraph


@dataclass(frozen=True, slots=True)
class AncestralSourcePruning:
    """The reduced graph, query and inputs, or the original problem if blocked.

    `blocking_roles` gives zero-based source indices and offending vertices.
    `source_formulas` expresses each returned kernel from its original source.
    """

    graph: Graph
    query: Probability
    sources: tuple[Probability, ...]
    source_formulas: tuple[ProbabilityExpression, ...]
    blocking_roles: tuple[tuple[int, str], ...]


def _topology(graph: Graph) -> DirectedBidirectedGraph:
    if not isinstance(graph, (DAG, AcyclicDirectedBidirectedGraph)):
        raise IdentificationDomainError("data fusion requires a validated DAG or ADMG")
    return graph.topology


def _kernel_vertices(term: Probability, nodes: frozenset[str]) -> None:
    if not isinstance(term, Probability):
        raise IdentificationDomainError("source kernels must be Probability terms")
    if not (set(term.variables) | set(term.conditioned_on) | set(term.interventions)) <= nodes:
        raise IdentificationDomainError("kernel roles must name graph vertices")


def plan_ancestral_source_pruning(
    graph: Graph,
    query: Probability,
    sources: Sequence[Probability],
) -> AncestralSourcePruning:
    """Restrict supplied kernels by Tabell et al. (2026), Definition 6 and Theorem 7.

    The query is unconditional in its intervention regime. Each retained
    source keeps its full intervention and conditioning sets. A graph is
    induced only when every input action and condition is a proper directed
    ancestor of some query outcome.
    """
    topology = _topology(graph)
    nodes = frozenset(topology.nodes)
    _kernel_vertices(query, nodes)
    inputs = tuple(sources)
    for source in inputs:
        _kernel_vertices(source, nodes)
    if query.conditioned_on:
        raise IdentificationDomainError("ancestral pruning requires an unconditional causal query")

    keep = topology.directed_ancestors_reflexive(query.variables)
    ancestors = {u for u, v in topology.directed if v in keep}
    blocking: list[tuple[int, str]] = []
    for i, source in enumerate(inputs):
        roles = set(source.interventions) | set(source.conditioned_on)
        blocking.extend((i, v) for v in topology.nodes if v in roles - ancestors)
    if blocking:
        return AncestralSourcePruning(graph, query, inputs, inputs, tuple(blocking))

    reduced_query = Probability(query.variables, interventions=tuple(
        v for v in query.interventions if v in keep
    ))
    reduced_sources: list[Probability] = []
    formulas: list[ProbabilityExpression] = []
    for source in inputs:
        retained = tuple(v for v in source.variables if v in keep)
        if not retained:
            continue
        removed = tuple(v for v in source.variables if v not in keep)
        reduced_sources.append(Probability(
            retained, source.conditioned_on, source.interventions,
            conditioned_values=dict(source.conditioned_values),
        ))
        formulas.append(Summation(removed, source) if removed else source)
    return AncestralSourcePruning(
        induced_subgraph(graph, keep), reduced_query, tuple(reduced_sources), tuple(formulas), (),
    )


Rule = Literal["marginalize", "condition", "drop_observations", "observation_to_action", "chain"]


@dataclass(frozen=True, slots=True)
class DerivationStep:
    """One Table 2 rule referencing zero-based source or preceding step indices."""

    rule: Rule
    index: int
    variables: str | tuple[str, ...] = ()
    other: int | None = None


@dataclass(frozen=True, slots=True)
class KernelDerivation:
    query: Probability
    formula: ProbabilityExpression
    required_parameters: tuple[str, ...]


def _ordered(nodes: tuple[str, ...], members: set[str] | frozenset[str]) -> tuple[str, ...]:
    return tuple(v for v in nodes if v in members)


def _earlier(states: list[KernelDerivation], i: int | None) -> KernelDerivation:
    if type(i) is not int or not 0 <= i < len(states):
        raise IdentificationDomainError("derivation steps must refer to prior kernels")
    return states[i]


def check_kernel_derivation(
    graph: Graph,
    sources: Sequence[Probability],
    steps: Sequence[DerivationStep],
) -> KernelDerivation:
    """Replay prescribed do-search rules 1−, 2+, 4, 5, and 6+.

    Inputs name variables and regimes. Evaluate the formula only where each
    required source conditional and every derived denominator is supported.
    Additional context variables retained in the formula are returned as
    required parameters. The procedure checks one supplied derivation.
    """
    topology = _topology(graph)
    nodes = topology.nodes
    node_set = frozenset(nodes)
    positions = node_positions(nodes)
    states: list[KernelDerivation] = []
    for source in sources:
        _kernel_vertices(source, node_set)
        if source.conditioned_values:
            raise IdentificationDomainError("derivation inputs must use symbolic context labels")
        states.append(KernelDerivation(source, source, ()))
    if not states:
        raise IdentificationDomainError("a derivation requires at least one source")
    for step in steps:
        if not isinstance(step, DerivationStep):
            raise IdentificationDomainError("expected a DerivationStep")
        parent = _earlier(states, step.index)
        y, x, w = map(set, (
            parent.query.variables, parent.query.interventions, parent.query.conditioned_on,
        ))
        selected = normalize_seeds(positions, step.variables)
        formula = parent.formula
        if step.rule == "chain":
            other = _earlier(states, step.other)
            z = set(other.query.variables)
            if selected or not z <= w or x != set(other.query.interventions) or (
                w - z != set(other.query.conditioned_on)
            ):
                raise IdentificationDomainError("chain operands must have compatible kernel roles")
            y, w = y | z, w - z
            formula = Product((formula, other.formula))
        else:
            if not selected or step.other is not None:
                raise IdentificationDomainError("unary rules require nonempty selected vertices")
            if step.rule in ("condition", "marginalize"):
                if not selected < y:
                    raise IdentificationDomainError("selected vertices must be a proper outcome subset")
                y -= selected
                if step.rule == "condition":
                    w |= selected
                    formula = Ratio(formula, Summation(_ordered(nodes, y), formula))
                else:
                    formula = Summation(_ordered(nodes, selected), formula)
            elif step.rule in ("drop_observations", "observation_to_action"):
                if not selected <= w:
                    raise IdentificationDomainError("selected vertices must be conditioning variables")
                w -= selected
                outgoing = selected if step.rule == "observation_to_action" else frozenset()
                cut = AcyclicDirectedBidirectedGraph(DirectedBidirectedGraph(
                    nodes=nodes,
                    directed=((u, v) for u, v in topology.directed if u not in outgoing and v not in x),
                    bidirected=((u, v) for u, v in topology.bidirected if u not in x and v not in x),
                ))
                if not m_separated_sets(cut, y, selected, w | x):
                    raise IdentificationDomainError(f"{step.rule} fails the graphical separation test")
                x |= outgoing
            else:
                raise IdentificationDomainError("unknown kernel derivation rule")
        query = Probability(_ordered(nodes, y), _ordered(nodes, w), _ordered(nodes, x))
        parameters = _ordered(nodes, formula.free_variables - query.free_variables)
        states.append(KernelDerivation(query, formula, parameters))
    return states[-1]
