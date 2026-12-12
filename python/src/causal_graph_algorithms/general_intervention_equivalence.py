"""DAG equivalence under the general interventions of Yang et al. (2018)."""

from __future__ import annotations

from collections.abc import Iterable

from ._validation import node_positions, normalize_seeds
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .equivalence import dag_markov_equivalent
from .errors import GraphValidationError
from .soft_intervention import _comparison_names


def _augmented_dag(
    graph: DAG, names: tuple[str, ...], targets: tuple[frozenset[str], ...],
) -> DAG:
    topology = graph.topology
    return DAG.from_graph(DirectedBidirectedGraph(
        nodes=(*topology.nodes, *names),
        directed=(
            *topology.directed,
            *((root, vertex) for root, group in zip(names, targets, strict=True) for vertex in group),
        ),
    ))


def general_intervention_markov_equivalent(
    left: DAG, right: DAG, *, targets: Iterable[str | Iterable[str]],
) -> bool:
    """Compare DAGs with known, conservative general intervention targets.

    Theorem 3.14 of Yang, Katcoff and Uhler (2018) compares ordinary DAG
    equivalence after adding roots for the unions with each reference
    regime. An empty target set denotes an observational regime.
    """
    if not isinstance(left, DAG) or not isinstance(right, DAG):
        raise GraphValidationError("general-intervention equivalence requires two DAGs")
    if isinstance(targets, (str, bytes)):
        raise GraphValidationError("provide a collection of intervention target sets")
    positions = node_positions(left.topology.nodes)
    try:
        regimes = tuple(dict.fromkeys(normalize_seeds(positions, target) for target in targets))
    except TypeError as error:
        raise GraphValidationError("intervention target sets must be iterable") from error
    if not regimes or frozenset.intersection(*regimes):
        raise GraphValidationError("the intervention target collection must be conservative")
    if not dag_markov_equivalent(left, right):
        return False

    observational: frozenset[str] = frozenset()
    references = (observational,) if observational in regimes else regimes
    for reference in references:
        # Repeated union sets give one augmentation root, as in the paper.
        groups = tuple(dict.fromkeys(reference | target for target in regimes if reference != target))
        names = _comparison_names(set(positions), len(groups))
        if not dag_markov_equivalent(
            _augmented_dag(left, names, groups), _augmented_dag(right, names, groups),
        ):
            return False
    return True
