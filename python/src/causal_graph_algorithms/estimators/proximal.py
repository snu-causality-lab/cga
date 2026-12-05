"""Graphical side conditions and exact finite outcome bridges for proximal means."""

from collections.abc import Iterable
from fractions import Fraction

from .._validation import node_positions, normalize_seeds, require_vertex
from ..directed_bidirected import DAG, DirectedBidirectedGraph
from ..separation import d_separated_sets


class ProximalBridgeError(ValueError):
    """The supplied bridge equations do not determine the requested mean."""


def proximal_graph_conditions_hold(
    graph: DAG,
    *,
    treatment: str,
    outcome: str,
    treatment_proxy: str,
    outcome_proxy: str,
    latent_confounders: str | Iterable[str],
    covariates: str | Iterable[str] = (),
) -> bool:
    """Check sufficient graphical proxy and exchangeability conditions in a full DAG.

    Latent confounders and baseline covariates must precede treatment in the
    sense of being nondescendants. Positive support and completeness in the
    causal model are premises for the caller to justify.
    """
    if not isinstance(graph, DAG):
        raise ValueError("proximal conditions require a validated DAG with explicit latent vertices")
    topology = graph.topology
    positions = node_positions(topology.nodes)
    roles = (treatment, outcome, treatment_proxy, outcome_proxy)
    for role in roles:
        require_vertex(positions, role)
    latent = normalize_seeds(positions, latent_confounders)
    baseline = normalize_seeds(positions, covariates)
    given = latent | baseline
    if not latent or len(set(roles)) != len(roles) or given.intersection(roles) or latent & baseline:
        raise ValueError("proximal roles must be disjoint, with at least one latent confounder")
    if given & topology.directed_descendants_reflexive((treatment,)):
        return False

    if not d_separated_sets(graph, treatment_proxy, outcome, given | {treatment}):
        return False
    if not d_separated_sets(graph, outcome_proxy, (treatment, treatment_proxy), given):
        return False
    backdoor = DAG.from_graph(DirectedBidirectedGraph(
        nodes=topology.nodes,
        directed=((a, b) for a, b in topology.directed if a != treatment),
    ))
    return d_separated_sets(backdoor, treatment, outcome, given)


def _exact(value: int | Fraction) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise ValueError("proximal tables require integers or Fractions")
    return Fraction(value)


def _probabilities(values: Iterable[int | Fraction]) -> list[Fraction]:
    probabilities = [_exact(value) for value in values]
    if any(value < 0 for value in probabilities) or sum(probabilities) != 1:
        raise ValueError("each probability vector must be nonnegative and sum exactly to one")
    return probabilities


def proximal_mean_from_tables(
    proxy_probabilities: Iterable[Iterable[int | Fraction]],
    outcome_means: Iterable[int | Fraction],
    outcome_proxy_marginal: Iterable[int | Fraction],
) -> Fraction:
    """Evaluate the exact finite outcome bridge for a single treatment level.

    Rows of the matrix contain P(W | A=a, Z=z) for supported proxy levels
    and entries of outcome_means contain E[Y | A=a, Z=z] in the same order.
    Weight the bridge by P(W) in the matrix's column order. Raise
    ProximalBridgeError if the bridge equations are inconsistent or two
    solutions give different means.
    """
    marginal = _probabilities(outcome_proxy_marginal)
    matrix = [_probabilities(row) for row in proxy_probabilities]
    means = [_exact(value) for value in outcome_means]
    width = len(marginal)
    if not matrix or len(matrix) != len(means) or any(len(row) != width for row in matrix):
        raise ValueError("bridge rows and means must align with the outcome proxy levels")
    zero_mass_levels = [column for column, mass in enumerate(marginal) if not mass]
    if any(row[column] for row in matrix for column in zero_mass_levels):
        raise ValueError("a proxy level with zero marginal mass cannot have positive conditional mass")

    equations = [row + [value] for row, value in zip(matrix, means, strict=True)]
    # Track the residual target p^T h, combining only the observed bridge equations.
    target = marginal + [Fraction(0)]
    equations.append(target)
    rank = 0
    for column in range(width):
        pivot = next((index for index in range(rank, len(means)) if equations[index][column]), None)
        if pivot is None:
            continue
        equations[rank], equations[pivot] = equations[pivot], equations[rank]
        divisor = equations[rank][column]
        row = [entry / divisor for entry in equations[rank]]
        for reduced in equations[rank + 1:]:
            coefficient = reduced[column]
            if coefficient:
                reduced[column:] = [
                    value - coefficient * entry
                    for value, entry in zip(reduced[column:], row[column:], strict=True)
                ]
        rank += 1

    if any(row[-1] for row in equations[rank:-1]):
        raise ProximalBridgeError("outcome bridge equations have no solution")
    if any(target[:-1]):
        raise ProximalBridgeError("the requested mean varies across outcome bridges")
    return -target[-1]
