"""Graph operations for constrained discovery and intervention design."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import combinations
from typing import Literal

from ._validation import node_positions, normalize_pair, normalize_seeds, require_vertex
from .adjustment import _endpoint, _first_edges, adjustment_set_is_valid
from .dag_enumeration import iter_dag_extensions
from .directed_bidirected import DAG, DirectedBidirectedGraph
from .endpoint_marked import Mark
from .equivalence import dag_markov_equivalent
from .errors import GraphValidationError
from .identification import _topological_order
from .ida import ParentSet
from .meek import meek_closure
from .pdag import (
    BackgroundKnowledge, CPDAG, MPDAG, NoConsistentExtension, PDAG, PDAGDomainError,
    PDAGView, _TOKEN as _PDAG_TOKEN,
)
from .separator_search import SearchBudgetExceeded


def find_incremental_dag_extension(graph: PDAGView) -> DAG | NoConsistentExtension:
    """Find a consistent extension by incremental potential-sink elimination.

    Wienöbst, Bannach and Liśkiewicz (2021), §4 and Lemma 4.7.
    The counters track missing adjacencies. A heap breaks sink ties by
    vertex order. The work is O(n log n + Δm), where Δ is maximum degree.
    """
    if not isinstance(graph, (PDAG, CPDAG, MPDAG)):
        raise PDAGDomainError("consistent extension requires a PDAG, CPDAG, or MPDAG view")
    raw = graph.topology
    positions = node_positions(raw.nodes)
    skeleton: dict[str, set[str]] = {vertex: set() for vertex in raw.nodes}
    lines: dict[str, set[str]] = {vertex: set() for vertex in raw.nodes}
    parents: dict[str, set[str]] = {vertex: set() for vertex in raw.nodes}
    children: dict[str, set[str]] = {vertex: set() for vertex in raw.nodes}
    arrows: set[tuple[str, str]] = set()
    for a, at_a, b, at_b in raw.edges:
        skeleton[a].add(b)
        skeleton[b].add(a)
        if at_a == at_b == Mark.TAIL:
            lines[a].add(b)
            lines[b].add(a)
        else:
            left, right = (a, b) if at_b == Mark.ARROW else (b, a)
            arrows.add((left, right))
            parents[right].add(left)
            children[left].add(right)
    blockers = {
        v: sum(b not in skeleton[a] for a, b in combinations(lines[v], 2))
        + sum(b not in skeleton[a] for a in lines[v] for b in parents[v])
        for v in raw.nodes
    }

    def ready(vertex: str) -> bool:
        return not children[vertex] and blockers[vertex] == 0

    pending = [positions[v] for v in raw.nodes if ready(v)]
    heapify(pending)
    removed = 0
    while pending:
        sink = raw.nodes[heappop(pending)]
        removed += 1
        for neighbor in lines[sink]:
            was_ready = ready(neighbor)
            lines[neighbor].remove(sink)
            blockers[neighbor] -= sum(
                v not in skeleton[sink] for v in lines[neighbor] | parents[neighbor]
            )
            arrows.add((neighbor, sink))
            if ready(neighbor) and not was_ready:
                heappush(pending, positions[neighbor])
        for parent in parents[sink]:
            children[parent].remove(sink)
            if ready(parent):
                heappush(pending, positions[parent])
    if removed != len(raw.nodes):
        return NoConsistentExtension(graph, "input_unextendable", _token=_PDAG_TOKEN)
    return DAG.from_graph(DirectedBidirectedGraph(nodes=raw.nodes, directed=arrows))


def covered_edge_reversal_path(source: DAG, target: DAG) -> tuple[tuple[str, str], ...]:
    """Give a shortest list of arrows to reverse between equivalent DAGs.

    Chickering (1995), Find-Edge and Theorem 2. Each pair gives the
    direction immediately before its reversal. The source order breaks ties.
    """
    if not isinstance(source, DAG) or not isinstance(target, DAG):
        raise GraphValidationError("covered reversals require two DAG views")
    if not dag_markov_equivalent(source, target):
        raise GraphValidationError("covered reversals require Markov-equivalent DAGs")
    current = set(source.topology.directed)
    remaining = current - target.topology.directed
    steps = []
    while remaining:
        graph = DirectedBidirectedGraph(nodes=source.topology.nodes, directed=current)
        positions = node_positions(_topological_order(graph))
        left, right = min(remaining, key=lambda edge: (positions[edge[1]], -positions[edge[0]]))
        steps.append((left, right))
        remaining.remove((left, right))
        current.remove((left, right))
        current.add((right, left))
    return tuple(steps)


@dataclass(frozen=True, slots=True)
class ParentAdjustmentFailure:
    """A pair for which the guess's identifying statement fails in the truth."""

    treatment: str
    outcome: str
    strategy: Literal["unidentified", "marginal", "adjustment"]
    adjustment: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ParentAdjustmentIdentificationDistance:
    failures: tuple[ParentAdjustmentFailure, ...]

    @property
    def count(self) -> int:
        return len(self.failures)


def parent_adjustment_identification_distance(
    truth: DAG | CPDAG,
    guess: DAG | CPDAG,
    *,
    pairs: Iterable[tuple[str, str]] | None = None,
) -> ParentAdjustmentIdentificationDistance:
    """Count incorrect parent-strategy statements for ordered treatment/outcome pairs.

    Henckel, Würtzen and Weichwald (2024), Example 2, Algorithm 1, and
    Definition 5. For an amenable pair the guess predicts the marginal
    if the outcome is a parent of the treatment, and uses parent adjustment
    otherwise. Both graphs must have the same labeled vertices.
    """
    if not isinstance(truth, (DAG, CPDAG)) or not isinstance(guess, (DAG, CPDAG)):
        raise GraphValidationError("Parent-AID requires two DAG or CPDAG views")
    positions = node_positions(truth.topology.nodes)
    if positions.keys() != set(guess.topology.nodes):
        raise GraphValidationError("Parent-AID requires the same labeled vertices")
    if pairs is None:
        queries = tuple((a, b) for a in positions for b in positions if a != b)
    else:
        try:
            query_set = {normalize_pair(pair, positions, relation="effect query") for pair in pairs}
        except TypeError as error:
            raise GraphValidationError("effect queries must be iterable") from error
        queries = tuple(sorted(query_set, key=lambda pair: (positions[pair[0]], positions[pair[1]])))
    truth_raw = _endpoint(truth.topology)
    guess_raw = _endpoint(guess.topology)
    failures = []
    for treatment, outcome in queries:
        x, y = frozenset((treatment,)), frozenset((outcome,))
        truth_first = _first_edges(truth_raw, x, y)
        guess_first = _first_edges(guess_raw, x, y)
        parents = guess_raw.directed_parents(treatment)
        if any(guess_raw.edge(a, b) == (Mark.TAIL, Mark.TAIL) for a, b in guess_first):
            if all(truth_raw.edge(a, b) == (Mark.TAIL, Mark.ARROW) for a, b in truth_first):
                failures.append(ParentAdjustmentFailure(treatment, outcome, "unidentified", ()))
        elif outcome in parents:
            if truth_first:
                failures.append(ParentAdjustmentFailure(treatment, outcome, "marginal", ()))
        elif not adjustment_set_is_valid(truth, interventions=x, outcomes=y, adjustment=parents):
            ordered = tuple(vertex for vertex in positions if vertex in parents)
            failures.append(ParentAdjustmentFailure(treatment, outcome, "adjustment", ordered))
    return ParentAdjustmentIdentificationDistance(tuple(failures))


def ida_parent_sets_with_knowledge(
    graph: CPDAG,
    treatment: str,
    *,
    knowledge: BackgroundKnowledge | None = None,
    nonancestors: Iterable[tuple[str, str]] = (),
    max_extensions: int = 100_000,
) -> frozenset[ParentSet]:
    """List treatment parent sets under direct and nonancestral background claims.

    A pair (a, b) in nonancestors rules out any directed path from a to b.
    This bounded reference implementation returns the parent-set support
    underlying Fang and He (2020), Algorithm 5, by filtering DAG extensions.
    The cap counts extensions tested after imposing the direct knowledge.
    Exhausting it raises SearchBudgetExceeded instead of returning a partial result.
    """
    if not isinstance(graph, CPDAG):
        raise PDAGDomainError("IDA with background knowledge requires a CPDAG")
    if type(max_extensions) is not int or max_extensions < 1:
        raise PDAGDomainError("max_extensions must be a positive integer")
    positions = node_positions(graph.topology.nodes)
    try:
        require_vertex(positions, treatment)
        claims = tuple(normalize_pair(pair, positions, relation="nonancestry") for pair in nonancestors)
    except (TypeError, GraphValidationError) as error:
        raise PDAGDomainError("nonancestry claims and treatment must name known vertices") from error
    restricted = meek_closure(graph, knowledge=knowledge) if knowledge is not None else graph
    if isinstance(restricted, NoConsistentExtension):
        return frozenset()
    support = set()
    for count, dag in enumerate(iter_dag_extensions(restricted), 1):
        if count > max_extensions:
            raise SearchBudgetExceeded("max_extensions exceeded while enforcing nonancestry")
        if all(b not in dag.topology.directed_descendants_strict(a) for a, b in claims):
            support.add(dag.topology.directed_parents(treatment))
    return frozenset(support)


@dataclass(frozen=True, slots=True)
class InterventionalAncestryCoarsening:
    """Clusters, intervened ancestor signatures, and directed cluster-index pairs."""

    clusters: tuple[tuple[str, ...], ...]
    intervened_ancestors: tuple[tuple[str, ...], ...]
    edges: tuple[tuple[int, int], ...]


def interventional_ancestry_coarsening(
    graph: DAG, targets: Iterable[str | Iterable[str]],
) -> InterventionalAncestryCoarsening:
    """Coarsen a known DAG by equality of reflexive intervened ancestor sets.

    Madaleno, Misra and Markham (2026), Definitions 1 and 8. Target
    sets are experimental regimes. Cluster identifiers are zero-based
    positions ordered by the first vertex of each cluster.
    """
    if not isinstance(graph, DAG):
        raise GraphValidationError("interventional coarsening requires a DAG")
    if isinstance(targets, (str, bytes)):
        raise GraphValidationError("supply a collection of intervention target sets")
    raw = graph.topology
    positions = node_positions(raw.nodes)
    try:
        intervened = frozenset(node for target in targets for node in normalize_seeds(positions, target))
    except TypeError as error:
        raise GraphValidationError("intervention target sets must be iterable") from error
    signatures: dict[str, frozenset[str]] = {}
    parents: dict[str, set[str]] = {vertex: set() for vertex in raw.nodes}
    for a, b in raw.directed:
        parents[b].add(a)
    for node in _topological_order(raw):
        signature = {node} if node in intervened else set()
        for parent in parents[node]:
            signature.update(signatures[parent])
        signatures[node] = frozenset(signature)
    groups: dict[frozenset[str], list[str]] = {}
    for node in raw.nodes:
        groups.setdefault(signatures[node], []).append(node)
    clusters = tuple(tuple(group) for group in groups.values())
    memberships = {node: index for index, group in enumerate(clusters) for node in group}
    edges = tuple(sorted({(memberships[a], memberships[b]) for a, b in raw.directed
                          if memberships[a] != memberships[b]}))
    ancestors = tuple(tuple(v for v in raw.nodes if v in signature) for signature in groups)
    return InterventionalAncestryCoarsening(clusters, ancestors, edges)
