"""Finite posterior specializations of two causal acquisition scores."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite, log
from typing import TypeAlias, TypeVar

from .directed_bidirected import DAG


_Rational: TypeAlias = Fraction | int
_Likelihood: TypeAlias = Mapping[str, _Rational]
_GraphState: TypeAlias = tuple[frozenset[tuple[str, str]], str]
_State = TypeVar("_State", bound=Hashable)


@dataclass(frozen=True, slots=True)
class CausalInformationScore:
    """Mutual information in nats and its ratio to experimental cost."""

    information_gain: float
    information_per_cost: float


def _mass_function(
    values: Mapping[_State, _Rational], role: str,
) -> dict[_State, Fraction]:
    if not isinstance(values, Mapping):
        raise ValueError(f"{role} must be a mapping of exact masses")
    if any(isinstance(mass, bool) or not isinstance(mass, (int, Fraction)) or mass < 0 for mass in values.values()):
        raise ValueError(f"{role} must have nonnegative rational masses")
    if sum(values.values()) != 1:
        raise ValueError(f"{role} must sum to one")
    return {state: Fraction(mass) for state, mass in values.items()}


def _likelihood_rows(
    likelihoods: Mapping[_State, _Likelihood], states: set[_State],
) -> dict[_State, dict[str, Fraction]]:
    if not isinstance(likelihoods, Mapping) or set(likelihoods) != states:
        raise ValueError("outcome likelihoods must have one row for every supplied state")
    rows = {state: _mass_function(row, "each likelihood row") for state, row in likelihoods.items()}
    if any(not isinstance(symbol, str) for row in rows.values() for symbol in row):
        raise ValueError("outcome labels must be strings")
    return rows


def _score(joint: Mapping[tuple[_State, str], Fraction], cost: _Rational) -> CausalInformationScore:
    if isinstance(cost, bool) or not isinstance(cost, (int, Fraction)) or cost <= 0:
        raise ValueError("experimental cost must be a positive rational")
    try:
        numeric_cost = float(cost)
    except OverflowError as error:
        raise ValueError("experimental cost exceeds the floating-point range") from error
    if numeric_cost == 0 or not isfinite(numeric_cost):
        raise ValueError("experimental cost exceeds the floating-point range")

    state_mass: dict[_State, Fraction] = defaultdict(Fraction)
    outcome_mass: dict[str, Fraction] = defaultdict(Fraction)
    for (state, outcome), mass in joint.items():
        state_mass[state] += mass
        outcome_mass[outcome] += mass

    terms = []
    for (state, outcome), mass in joint.items():
        if mass == 0:
            continue
        ratio = mass / (state_mass[state] * outcome_mass[outcome])
        terms.append(float(mass) * (log(ratio.numerator) - log(ratio.denominator)))
    gain = max(0.0, fsum(terms))
    per_cost = gain / numeric_cost
    if not isfinite(per_cost):
        raise ValueError("information per cost exceeds the floating-point range")
    return CausalInformationScore(gain, per_cost)


def causal_entropy_score(
    posterior: Mapping[tuple[DAG, str], _Rational],
    likelihoods: Mapping[tuple[DAG, str], _Likelihood],
    *,
    cost: _Rational = 1,
) -> CausalInformationScore:
    """Compute finite causal entropy search (Branchini et al. 2023, Equation 7).

    A posterior atom pairs a candidate DAG with a discrete label for the
    optimum outcome. Each likelihood row is the distribution of the entire
    observed outcome of one proposed experiment conditional on that atom.
    Reordered representations of the same DAG are merged before computing
    information. Probability arithmetic before the logarithms is exact.
    """
    weights = _mass_function(posterior, "posterior")
    vertices = None
    for state in weights:
        if not isinstance(state, tuple) or len(state) != 2:
            raise ValueError("causal entropy states must be DAG and optimum-label pairs")
        graph, optimum = state
        if not isinstance(graph, DAG) or not isinstance(optimum, str):
            raise ValueError("causal entropy states must be DAG and optimum-label pairs")
        graph_vertices = frozenset(graph.topology.nodes)
        if vertices is not None and vertices != graph_vertices:
            raise ValueError("candidate DAGs must share the same vertex labels")
        vertices = graph_vertices
    rows = _likelihood_rows(likelihoods, set(weights))
    joint: dict[tuple[_GraphState, str], Fraction] = defaultdict(Fraction)
    for (graph, optimum), mass in weights.items():
        for outcome, probability in rows[(graph, optimum)].items():
            joint[((graph.topology.directed, optimum), outcome)] += mass * probability
    return _score(joint, cost)


def multifidelity_information_score(
    posterior: Mapping[tuple[str, ...], _Rational],
    *,
    fidelity: int,
    likelihoods: Mapping[str, _Likelihood],
    cost: _Rational,
) -> CausalInformationScore:
    """Score a finite multi-fidelity experiment (Zhang et al. 2023, Equations 2–3).

    Posterior atoms are tuples of model labels ordered from lowest fidelity
    to the target SCM at the highest fidelity. The zero-based fidelity
    chooses the experiment's likelihood row. The score marginalizes the
    other SCMs before computing information about the highest fidelity.
    """
    weights = _mass_function(posterior, "joint posterior")
    width = 0
    for atom in weights:
        if not isinstance(atom, tuple) or not atom or any(not isinstance(label, str) for label in atom):
            raise ValueError("posterior atoms must be nonempty tuples of SCM labels")
        if width and len(atom) != width:
            raise ValueError("all SCM tuples must have the same fidelity count")
        width = len(atom)
    if type(fidelity) is not int or not 0 <= fidelity < width:
        raise ValueError("fidelity must be a valid zero-based index")

    rows = _likelihood_rows(likelihoods, {atom[fidelity] for atom in weights})
    joint: dict[tuple[str, str], Fraction] = defaultdict(Fraction)
    for atom, mass in weights.items():
        for outcome, probability in rows[atom[fidelity]].items():
            joint[(atom[-1], outcome)] += mass * probability
    return _score(joint, cost)
