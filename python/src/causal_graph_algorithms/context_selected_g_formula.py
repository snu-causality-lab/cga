"""A fully observed context-selected g-formula with checked overlap."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import product

from ._validation import require_vertex
from .directed_bidirected import DAG
from .errors import IdentificationDomainError
from .identification import _ancestors_within, _topological_order

_ObservedCell = tuple[frozenset[str], tuple[str, ...]]
_KernelRow = tuple[str, ...]


def context_selected_g_formula(
    graph: DAG,
    *,
    selector: str,
    state_spaces: Mapping[str, Sequence[str]],
    observed: Mapping[_ObservedCell, int | Fraction],
    outcomes: Mapping[str, str],
    interventions: Mapping[str, str] | None = None,
) -> Fraction:
    """Evaluate Lee et al. (UAI 2024), Eq. (2), with parent overlap.

    The labelled selection DAG is supplied as its underlying DAG, with
    selector arrows to every selectable target. Key each observed mass by
    (the variables set by the selector, the tuple of ordinary variable
    values in graph node order). The table may omit zero cells. The target
    intervenes on ordinary variables as requested and sets the selector
    to its all-laidback configuration.

    Assume a compatible fully observed context-selected SCM with
    independent errors. Every conditional evaluated by the formula must
    have a positive observed denominator in the vertex's laidback
    contexts. Missing support raises IdentificationDomainError.
    """
    if not isinstance(graph, DAG):
        raise IdentificationDomainError("context selection requires a fully observed DAG")
    topology = graph.topology
    positions = {v: i for i, v in enumerate(topology.nodes)}
    require_vertex(positions, selector)
    ordinary = tuple(v for v in topology.nodes if v != selector)
    ordinary_set = frozenset(ordinary)
    outcome_set = frozenset(outcomes)
    assigned = interventions if interventions is not None else {}
    treatment_set = frozenset(assigned)
    if not outcome_set or not outcome_set.union(treatment_set) <= ordinary_set:
        raise IdentificationDomainError("query must use ordinary variables and nonempty outcomes")
    if outcome_set & treatment_set:
        raise IdentificationDomainError("outcomes and interventions must be disjoint")
    if state_spaces.keys() != ordinary_set:
        raise IdentificationDomainError("state spaces must cover exactly the ordinary variables")
    spaces = {v: tuple(state_spaces[v]) for v in ordinary}
    for v, states in spaces.items():
        if isinstance(state_spaces[v], str) or not states or not all(
            isinstance(value, str) for value in states
        ) or len(set(states)) != len(states):
            raise IdentificationDomainError(f"state space for {v!r} must list distinct states")
    for v, value in {**outcomes, **assigned}.items():
        if value not in spaces[v]:
            raise IdentificationDomainError(f"query value outside the domain for {v!r}")

    selectable = topology.directed_children(selector)
    ancestors = _ancestors_within(topology, outcome_set, ordinary_set - treatment_set)
    factors = tuple(v for v in _topological_order(topology) if v in ancestors)
    index = {v: i for i, v in enumerate(ordinary)}
    parent_lists = {
        v: tuple(p for p in ordinary if (p, v) in topology.directed) for v in factors
    }
    numerator: dict[str, dict[tuple[_KernelRow, str], Fraction]] = {
        v: defaultdict(Fraction) for v in factors
    }
    denominator: dict[str, dict[_KernelRow, Fraction]] = {
        v: defaultdict(Fraction) for v in factors
    }
    total = Fraction()
    for (serious, values), mass in observed.items():
        if not isinstance(serious, frozenset) or not serious <= selectable:
            raise IdentificationDomainError("selector targets must be children of the selector")
        if not isinstance(values, tuple) or len(values) != len(ordinary) or any(
            value not in spaces[v] for v, value in zip(ordinary, values)
        ):
            raise IdentificationDomainError("observed cell is outside the ordinary state spaces")
        if type(mass) is not int and not isinstance(mass, Fraction):
            raise IdentificationDomainError("observed masses must be rational")
        if mass < 0:
            raise IdentificationDomainError("observed masses must be nonnegative")
        total += mass
        for v in factors:
            if v not in serious:
                parents = tuple(values[index[p]] for p in parent_lists[v])
                numerator[v][(parents, values[index[v]])] += mass
                denominator[v][parents] += mass
    if total != 1:
        raise IdentificationDomainError("observed masses must sum to one")

    summed = tuple(v for v in factors if v not in outcomes)
    total_mass = Fraction()
    for states in product(*(spaces[v] for v in summed)):
        row = {**outcomes, **assigned, **dict(zip(summed, states))}
        summand = Fraction(1)
        for v in factors:
            parents = tuple(row[p] for p in parent_lists[v])
            available = denominator[v][parents]
            if available <= 0:
                raise IdentificationDomainError(f"no laidback parent support for {v!r} at {parents!r}")
            summand *= numerator[v][(parents, row[v])] / available
        total_mass += summand
    return total_mass
