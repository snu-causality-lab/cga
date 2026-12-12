"""Cut-configuration counting for an undirected chordal CPDAG component."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from ._validation import node_positions, normalize_seeds
from .adaptive_intervention import undirected_chain_components
from .cpdag_sampling import count_cpdag_dags
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .meek import meek_closure
from .pdag import BackgroundKnowledge, CPDAG, MPDAG, NoConsistentExtension
from .separator_search import SearchBudgetExceeded


@dataclass(frozen=True, slots=True)
class InterventionCutConfiguration:
    orientations: tuple[tuple[str, str], ...]
    essential_graph: MPDAG
    dag_count: int
    prior_mass: Fraction


def enumerate_intervention_cut_configurations(
    graph: CPDAG, *, targets: str | Iterable[str], max_configurations: int = 100_000,
) -> tuple[InterventionCutConfiguration, ...]:
    """Count extensions per cut, using Zhou et al. (2024), Appendix E.

    Input is one nonempty connected undirected chordal CPDAG. Only edges
    with exactly one target endpoint are enumerated. Each valid assignment
    is closed by Meek and counted by Clique-Picking on its undirected
    components. The number of attempted cut assignments is bounded.
    """
    if not isinstance(graph, CPDAG):
        raise GraphValidationError("cut configuration enumeration requires a CPDAG")
    topology = graph.topology
    if any(a is not Mark.TAIL or b is not Mark.TAIL for _, a, _, b in topology.edges):
        raise GraphValidationError("the CPDAG must be undirected")
    if len(topology.nodes) != 1 and undirected_chain_components(graph) != (topology,):
        raise GraphValidationError("the CPDAG must be nonempty and connected")
    if type(max_configurations) is not int or max_configurations < 1:
        raise GraphValidationError("max_configurations must be a positive integer")
    selected = normalize_seeds(node_positions(topology.nodes), targets)
    crossing = tuple(
        ((a, b), (b, a)) for a, _, b, _ in topology.edges if (a in selected) != (b in selected)
    )
    if (1 << len(crossing)) > max_configurations:
        raise SearchBudgetExceeded(f"cut configurations exceed max_configurations={max_configurations}")

    count = count_cpdag_dags(graph)
    outcomes = []
    for orientations in product(*crossing):
        closed = meek_closure(graph, knowledge=BackgroundKnowledge(required=orientations))
        if isinstance(closed, NoConsistentExtension):
            continue
        residual = CPDAG.from_graph(EndpointMarkedGraph(
            nodes=topology.nodes,
            edges=(edge for edge in closed.topology.edges if edge[1] is edge[3] is Mark.TAIL),
        ))
        multiplicity = count_cpdag_dags(residual)
        outcomes.append(InterventionCutConfiguration(
            orientations, closed, multiplicity, Fraction(multiplicity, count),
        ))
    if sum(row.dag_count for row in outcomes) != count:
        raise RuntimeError("the cut configurations did not partition the CPDAG's DAG extensions")
    return tuple(outcomes)
