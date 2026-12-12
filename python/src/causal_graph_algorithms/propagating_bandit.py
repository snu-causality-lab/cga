"""Exact propagation and experiment-mixture scores for binary causal bandits."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import TypeAlias

from ._validation import node_positions, require_vertex
from .directed_bidirected import DAG
from .errors import GraphValidationError
from .separator_search import SearchBudgetExceeded


_Rational: TypeAlias = Fraction | int
_Context: TypeAlias = tuple[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class BanditParentContext:
    """One local parent assignment and its exposure probabilities across arms."""

    node: str
    parents: tuple[str, ...]
    parent_bits: tuple[int, ...]
    exposure_probabilities: tuple[Fraction, ...]


@dataclass(frozen=True, slots=True)
class PropagatingBanditProbabilities:
    """Exact reward and context probabilities in supplied intervention order."""

    reward_probabilities: tuple[Fraction, ...]
    contexts: tuple[BanditParentContext, ...]


def propagating_bandit_probabilities(
    graph: DAG,
    conditional_ones: Mapping[str, Mapping[tuple[int, ...], _Rational]],
    *,
    reward: str,
    interventions: Iterable[Mapping[str, int]],
    max_assignments: int = 100_000,
) -> PropagatingBanditProbabilities:
    """Compute the known-mechanism probabilities in Yabe et al. (2018), §3.1.

    Supply each vertex's exact probability of being one for every binary
    assignment to its parents, with parents in the graph's node order. Each
    arm maps only manipulated vertices to their fixed bits. Parent exposure
    is zero whenever the vertex's own mechanism is replaced by an arm.
    """
    if not isinstance(graph, DAG):
        raise GraphValidationError("causal bandit propagation requires a validated DAG")
    if type(max_assignments) is not int or max_assignments < 0:
        raise GraphValidationError("max_assignments must be a nonnegative integer")
    topology = graph.topology
    nodes = topology.nodes
    positions = node_positions(nodes)
    require_vertex(positions, reward)
    if not isinstance(conditional_ones, Mapping) or set(conditional_ones) != set(nodes):
        raise GraphValidationError("supply one conditional probability table for every vertex")
    parents = {}
    cpts: dict[str, dict[tuple[int, ...], Fraction]] = {}
    for node in nodes:
        parents[node] = tuple(sorted(topology.directed_parents(node), key=positions.__getitem__))
        rows = conditional_ones[node]
        if not isinstance(rows, Mapping) or len(rows) != 1 << len(parents[node]):
            raise GraphValidationError(f"{node!r} needs a complete binary parent table")
        checked = {}
        for bits, mass in rows.items():
            if (not isinstance(bits, tuple) or len(bits) != len(parents[node])
                    or any(type(bit) is not int or bit not in (0, 1) for bit in bits)):
                raise GraphValidationError(f"{node!r} has an invalid parent assignment")
            if isinstance(mass, bool) or not isinstance(mass, (int, Fraction)) or not 0 <= mass <= 1:
                raise GraphValidationError("conditional probabilities must be rationals in [0, 1]")
            checked[bits] = Fraction(mass)
        cpts[node] = checked

    arms = tuple(interventions)
    if not arms:
        raise GraphValidationError("supply at least one intervention arm")
    work = 0
    for arm in arms:
        if not isinstance(arm, Mapping):
            raise GraphValidationError("intervention arms must map vertices to fixed bits")
        for node, bit in arm.items():
            require_vertex(positions, node)
            if type(bit) is not int or bit not in (0, 1):
                raise GraphValidationError("intervention values must be binary integer bits")
        work += 1 << (len(nodes) - len(arm))
    if work > max_assignments:
        raise SearchBudgetExceeded("binary causal-bandit enumeration exceeds max_assignments")

    exposed: dict[_Context, list[Fraction]] = {(node, bits): [] for node in nodes for bits in sorted(cpts[node])}
    rewards = []
    for arm in arms:
        free = tuple(node for node in nodes if node not in arm)
        beta = dict.fromkeys(exposed, Fraction())
        reward_mass = Fraction()
        for bits in product((0, 1), repeat=len(free)):
            assignment = dict(arm)
            assignment.update(zip(free, bits))
            keys = [(node, tuple(assignment[parent] for parent in parents[node])) for node in free]
            mass = Fraction(1)
            for node, parent_bits in keys:
                p_one = cpts[node][parent_bits]
                mass *= p_one if assignment[node] else 1 - p_one
            if assignment[reward]:
                reward_mass += mass
            for key in keys:
                beta[key] += mass
        rewards.append(reward_mass)
        for key in exposed:
            exposed[key].append(beta[key])

    return PropagatingBanditProbabilities(
        tuple(rewards),
        tuple(BanditParentContext(node, parents[node], bits, tuple(beta)) for (node, bits), beta in exposed.items()),
    )


def propagating_bandit_design_score(
    probabilities: PropagatingBanditProbabilities,
    *,
    mixture: Iterable[_Rational],
    allowed_contexts: Iterable[_Context] | None = None,
) -> Fraction:
    """Evaluate the fixed-mixture objective in Yabe et al. (2018), Equation 8.

    Mixture entries follow intervention order. ``allowed_contexts`` may
    restrict evaluation to the retained sets J_n, giving each pair as
    (vertex, parent-bit tuple). Contexts exposed by no arm contribute zero.
    The offset uses the total number of local parent assignments.
    """
    weights = tuple(mixture)
    arms = len(probabilities.reward_probabilities)
    if len(weights) != arms or any(
        isinstance(weight, bool) or not isinstance(weight, (int, Fraction)) or weight < 0
        for weight in weights
    ):
        raise ValueError("the mixture must give one nonnegative rational weight per arm")
    if sum(weights) != 1:
        raise ValueError("mixture weights must sum to one")
    count = len(probabilities.contexts)
    available = {(row.node, row.parent_bits) for row in probabilities.contexts}
    selected = available if allowed_contexts is None else set(allowed_contexts)
    if not selected <= available:
        raise ValueError("allowed_contexts contains an unknown local parent assignment")
    totals = [Fraction() for _ in range(arms)]
    for row in probabilities.contexts:
        if (row.node, row.parent_bits) not in selected:
            continue
        beta = row.exposure_probabilities
        best = max(beta)
        if best == 0:
            continue
        denominator = best / count + sum(weight * term for weight, term in zip(weights, beta))
        for index, exposure in enumerate(beta):
            totals[index] += exposure**2 / denominator
    return max(totals)
