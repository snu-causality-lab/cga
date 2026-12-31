"""Graphical components of Schubert, Claassen and Magliacane's LOAD (AISTATS 2026)."""

from __future__ import annotations

from ._validation import node_positions, require_vertex
from .adjustment import _first_edges
from .conditional_independence import CIDomainError, CIOracle, CIStatement, SeparationCIOracle
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .pdag import CPDAG, PDAG, NoConsistentExtension, find_consistent_dag_extension
from .projection import latent_projection


class LOADDomainError(ValueError):
    """Malformed CPDAG query or a query outside LOAD's projection stage."""


def _query(graph: CPDAG, treatment: str, outcome: str) -> EndpointMarkedGraph:
    if not isinstance(graph, CPDAG):
        raise LOADDomainError("LOAD graph operations require a CPDAG")
    raw = graph.topology
    positions = node_positions(raw.nodes)
    try:
        require_vertex(positions, treatment)
        require_vertex(positions, outcome)
    except GraphValidationError as error:
        raise LOADDomainError(str(error)) from error
    if treatment == outcome:
        raise LOADDomainError("treatment and outcome must be distinct")
    return raw


def _local_test(raw: EndpointMarkedGraph, treatment: str, outcome: str, sibling: str,
                oracle: CIOracle) -> bool:
    if sibling == outcome or raw.edge(sibling, outcome) is not None:
        return False
    answer = oracle(CIStatement(sibling, outcome, raw.directed_parents(sibling) | {treatment}))
    if type(answer) is not bool:
        raise CIDomainError("an exact CI oracle must return bool")
    return answer


def load_local_amenability_test(graph: CPDAG, *, treatment: str, outcome: str,
                               sibling: str, oracle: CIOracle) -> bool:
    """Evaluate Algorithm 2 for a known treatment sibling.

    A sibling equal or adjacent to the outcome is an immediate False. Otherwise
    the only oracle query conditions on the treatment and the sibling's
    definite parents. Lemma 4.3 applies the conjunction of these tests when
    the outcome is a possible descendant of the treatment.
    """
    raw = _query(graph, treatment, outcome)
    if not isinstance(sibling, str) or sibling not in raw.undirected_neighbors(treatment):
        raise LOADDomainError("the nominated vertex must be an undirected sibling of the treatment")
    if not callable(oracle):
        raise CIDomainError("a callable CI oracle is required")
    return _local_test(raw, treatment, outcome, sibling, oracle)


def load_amenable(graph: CPDAG, *, treatment: str, outcome: str,
                  oracle: CIOracle | None = None) -> bool:
    """Check LOAD amenability using exact CI, optionally from a DAG representative.

    With no possibly directed treatment–outcome path, amenability holds
    vacuously and no sibling CI test is needed. A supplied oracle must give
    the exact conditional independencies of the CPDAG's DAG class.
    """
    raw = _query(graph, treatment, outcome)
    if oracle is not None and not callable(oracle):
        raise CIDomainError("a callable CI oracle is required")
    if outcome not in raw.possible_descendants_strict(treatment):
        return True
    siblings = raw.undirected_neighbors(treatment)
    if not siblings:
        return True
    if oracle is None:
        dag = find_consistent_dag_extension(graph)
        if isinstance(dag, NoConsistentExtension):
            raise RuntimeError("a CPDAG unexpectedly has no DAG extension")
        oracle = SeparationCIOracle(dag)
    return all(_local_test(raw, treatment, outcome, node, oracle)
               for node in raw.nodes if node in siblings)


def load_modified_forbidden_projection(graph: CPDAG, *, treatment: str, outcome: str) -> PDAG:
    """Lemma 4.4 projection for a possibly causal, amenable treatment–outcome pair.

    Remove the treatment's other possible descendants. Shortcut directed paths
    through those vertices and preserve undirected edges among retained vertices.
    Graphical amenability is checked directly before constructing the projection.
    The returned topology uses the literal projection marks. A shortcut can
    be reversible in the projected Markov class, so the result is a PDAG.
    """
    raw = _query(graph, treatment, outcome)
    first = _first_edges(raw, frozenset((treatment,)), frozenset((outcome,)))
    if not first:
        raise LOADDomainError("the outcome must be a possible descendant of the treatment")
    if any(raw.edge(start, end) != (Mark.TAIL, Mark.ARROW) for start, end in first):
        raise LOADDomainError("LOAD projection requires an adjustment-amenable treatment–outcome pair")

    excluded = raw.possible_descendants_strict(treatment) - {outcome}
    retained = tuple(node for node in raw.nodes if node not in excluded)
    directed = DAG.from_graph(DirectedBidirectedGraph(
        nodes=raw.nodes,
        directed=((source, target) for target in raw.nodes for source in raw.directed_parents(target)),
    ))
    projected = latent_projection(directed, retained).topology
    if projected.bidirected:
        raise LOADDomainError("LOAD's modified projection unexpectedly creates bidirected edges")
    undirected = (
        edge for edge in raw.edges
        if edge[1] is Mark.TAIL and edge[3] is Mark.TAIL
        and edge[0] not in excluded and edge[2] not in excluded
    )
    edges = [(source, Mark.TAIL, target, Mark.ARROW) for source, target in projected.directed]
    edges.extend(undirected)
    return PDAG.from_graph(EndpointMarkedGraph(nodes=retained, edges=edges))


def load_optimal_adjustment_set(graph: CPDAG, *, treatment: str, outcome: str) -> tuple[str, ...]:
    """Return the graphical O-set for the amenable branch of LOAD."""
    projected = load_modified_forbidden_projection(graph, treatment=treatment, outcome=outcome)
    parents = projected.topology.directed_parents(outcome) - {treatment}
    return tuple(node for node in projected.topology.nodes if node in parents)
