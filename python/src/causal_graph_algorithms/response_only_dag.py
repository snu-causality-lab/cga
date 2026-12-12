"""Graphical effect distinctions for response-only experiments on DAGs."""
from __future__ import annotations

from dataclasses import dataclass

from ._validation import node_positions, require_vertex
from .dag_enumeration import iter_dag_extensions
from .directed_bidirected import DAG
from .errors import GraphValidationError
from .pdag import CPDAG
from .separation import d_separated
from .separator_search import SearchBudgetExceeded


def _validate_labels(nodes: tuple[str, ...], treatment: str, outcome: str) -> None:
    positions = node_positions(nodes)
    require_vertex(positions, treatment)
    require_vertex(positions, outcome)
    if treatment == outcome:
        raise GraphValidationError("treatment and outcome must be distinct")


def _minimal_parents(graph: DAG, treatment: str, outcome: str) -> tuple[str, ...]:
    raw = graph.topology
    parents = raw.directed_parents(treatment)
    ordered = tuple(node for node in raw.nodes if node in parents)
    remaining = set(ordered)
    for node in ordered:
        others = remaining - {node}
        if d_separated(graph, node, outcome, others | {treatment}):
            remaining.remove(node)
    return tuple(node for node in ordered if node in remaining)


def minimal_parental_backdoor_set(graph: DAG, treatment: str, outcome: str) -> tuple[str, ...]:
    """Return the minimal parental back-door set for an ancestral treatment.

    Wang et al. (2020), Definition 1 and Algorithm 1. In the DAG,
    discard a treatment parent if it is d-separated from the response
    given the treatment and other currently retained parents.
    """
    if not isinstance(graph, DAG):
        raise GraphValidationError("minimal parental back-door search requires a DAG")
    _validate_labels(graph.topology.nodes, treatment, outcome)
    if outcome not in graph.topology.directed_descendants_strict(treatment):
        raise GraphValidationError("minimal parental back-door search requires an ancestral treatment")
    return _minimal_parents(graph, treatment, outcome)


@dataclass(frozen=True, slots=True)
class ResponseOnlyDAGGroup:
    """A parent signature, its number of DAGs, and shared treatment arrows.

    A signature of None means the treatment has no directed path to the
    outcome. An empty tuple denotes adjustment by the empty set.
    """

    minimal_parents: tuple[str, ...] | None
    dag_count: int
    common_incident_arrows: tuple[tuple[str, str], ...]


def group_response_only_dag_extensions(
    graph: CPDAG, treatment: str, outcome: str, *, max_extensions: int = 100_000,
) -> tuple[ResponseOnlyDAGGroup, ...]:
    """Group a bounded CPDAG class by its response-only graph signatures.

    The groups describe possible graphical adjustment formulas under
    Wang et al. (2020), §4.2 and Algorithms 1–2. All DAG extensions are
    counted. Distinguishing response distributions requires the paper's
    interventional-faithfulness assumption.
    """
    if not isinstance(graph, CPDAG):
        raise GraphValidationError("response-only DAG grouping requires a CPDAG")
    if type(max_extensions) is not int or max_extensions < 1:
        raise GraphValidationError("max_extensions must be a positive integer")
    nodes = graph.topology.nodes
    _validate_labels(nodes, treatment, outcome)
    positions = node_positions(nodes)
    counts: dict[tuple[str, ...] | None, int] = {}
    shared: dict[tuple[str, ...] | None, set[tuple[str, str]]] = {}
    for i, dag in enumerate(iter_dag_extensions(graph), 1):
        if i > max_extensions:
            raise SearchBudgetExceeded("response-only DAG grouping exceeds max_extensions")
        signature = None
        if outcome in dag.topology.directed_descendants_strict(treatment):
            signature = _minimal_parents(dag, treatment, outcome)
        incident = {edge for edge in dag.topology.directed if treatment in edge}
        if signature in counts:
            counts[signature] += 1
            shared[signature].intersection_update(incident)
        else:
            counts[signature] = 1
            shared[signature] = incident
    return tuple(
        ResponseOnlyDAGGroup(
            signature,
            count,
            tuple(sorted(shared[signature], key=lambda edge: (positions[edge[0]], positions[edge[1]]))),
        )
        for signature, count in counts.items()
    )
