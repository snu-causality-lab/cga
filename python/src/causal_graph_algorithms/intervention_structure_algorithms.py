"""Structure signatures, oracle learning and augmented-graph realizability."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from itertools import combinations, permutations
from typing import TypeAlias

from ._validation import node_positions, normalize_nodes, normalize_seeds
from .admg_projection import admg_to_mag
from .conditional_independence import CIDomainError, CIOracle, CIStatement
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .equivalence import dag_markov_equivalent
from .errors import GraphValidationError
from .intervention_verification import covered_edges
from .maximality import MaximalAncestralGraph
from .separator_search import SearchBudgetExceeded


_Arrow: TypeAlias = tuple[str, str]
_Triple: TypeAlias = tuple[str, str, str]
_TargetSet: TypeAlias = str | Iterable[str]
ContextAssignment: TypeAlias = frozenset[tuple[str, str]]


@dataclass(frozen=True, slots=True)
class IGSPEdgeStatus:
    """The two known-target IGSP predicates for one observational arrow."""

    edge: _Arrow
    intervention_covered: bool
    intervention_contradicting: bool


def known_target_igsp_edges(
    graph: DAG,
    regimes: Iterable[tuple[_TargetSet, DAG]],
    independent: Callable[[int, str, str], bool],
) -> tuple[IGSPEdgeStatus, ...]:
    """Evaluate Wang et al. (2017), Definitions 4.2–4.3.

    Use an observational minimal I-MAP and supplied regime minimal I-MAPs
    for the same permutation. The Boolean oracle receives a zero-based
    regime index and two vertices and reports marginal independence.
    """
    if not isinstance(graph, DAG) or not callable(independent):
        raise GraphValidationError("IGSP requires a DAG and a marginal independence oracle")
    nodes = graph.topology.nodes
    positions = node_positions(nodes)
    known = []
    for targets, dag in regimes:
        if not isinstance(dag, DAG) or set(dag.topology.nodes) != positions.keys():
            raise GraphValidationError("each regime I-MAP must be a DAG on the same vertices")
        known.append((normalize_seeds(positions, targets), dag.topology.directed))
    covered = set(covered_edges(graph))

    def marginal_ci(index: int, source: str, target: str) -> bool:
        answer = independent(index, source, target)
        if type(answer) is not bool:
            raise CIDomainError("the marginal independence oracle must return a boolean")
        return answer

    answer = []
    for source, target in sorted(
        graph.topology.directed, key=lambda edge: (positions[edge[0]], positions[edge[1]]),
    ):
        edge = (source, target)
        forward = tuple(i for i, (s, _) in enumerate(known) if source in s and target not in s)
        backward = tuple(i for i, (s, _) in enumerate(known) if target in s and source not in s)
        i_covered = edge in covered and all(edge not in known[i][1] for i in forward)
        contradicting = (
            bool(forward or backward)
            and all(marginal_ci(i, source, target) for i in forward)
            and (not backward or any(not marginal_ci(i, source, target) for i in backward))
        )
        answer.append(IGSPEdgeStatus(edge, i_covered, contradicting))
    return tuple(answer)


@dataclass(frozen=True, slots=True)
class CausalPartitionGraph:
    """A topologically ordered partition and its zero-based component arrows."""

    components: tuple[tuple[str, ...], ...]
    arrows: tuple[tuple[int, int], ...]


def learn_causal_partition_graph(
    nodes: Iterable[str], oracle: CIOracle, *, max_queries: int = 100_000,
) -> CausalPartitionGraph:
    """Learn the observational CCPG in Shiragur et al. (2024), Algorithms 1–2.

    Oracle answers must be the conditional independences of a faithful,
    causally sufficient DAG. The budget counts distinct CI statements.
    """
    if isinstance(nodes, (str, bytes, set, frozenset)):
        raise CIDomainError("nodes must be an ordered iterable of labels")
    ordered = normalize_nodes(nodes)
    universe = frozenset(ordered)
    if not callable(oracle) or type(max_queries) is not int or max_queries < 0:
        raise CIDomainError("supply a CI oracle and a nonnegative query limit")
    queries = 0

    @cache
    def ask(statement: CIStatement) -> bool:
        nonlocal queries
        if queries == max_queries:
            raise SearchBudgetExceeded("CCPG exceeded max_queries")
        queries += 1
        answer = oracle(statement)
        if type(answer) is not bool:
            raise CIDomainError("the CI oracle must return a boolean")
        return answer

    def independent(left: _TargetSet, right: _TargetSet, given: frozenset[str]) -> bool:
        a = frozenset((left,)) if isinstance(left, str) else frozenset(left)
        b = frozenset((right,)) if isinstance(right, str) else frozenset(right)
        return ask(CIStatement(a, b, given - a - b))

    def extend(prefix: frozenset[str]) -> frozenset[str]:
        remaining = universe - prefix
        type_i = {
            w for w in ordered if w in remaining
            for u, v in permutations((x for x in ordered if x != w), 2) if v in remaining
            if independent(u, v, prefix) and not independent(u, v, prefix | {w})
        }
        eligible = tuple(x for x in ordered if x in remaining - type_i)
        prior = tuple(x for x in ordered if x in prefix)
        type_ii = {
            w for w, v, other in permutations(eligible, 3) for u in prior
            if independent(u, other, prefix | {v}) and not independent(u, other, prefix | {v, w})
        }
        type_iii = {
            w for w, v in permutations(eligible, 2) for u in prior
            if not independent(u, v, prefix) and independent(u, w, prefix | {v})
            and not independent(v, w, prefix)
        }
        return remaining - type_i - type_ii - type_iii

    prefix: frozenset[str] = frozenset()
    components: list[tuple[str, ...]] = []
    while prefix != universe:
        layer = extend(prefix)
        if not layer:
            raise CIDomainError("the supplied CI oracle cannot extend the current CCPG prefix")
        remaining = set(layer)
        for vertex in ordered:
            if vertex not in remaining:
                continue
            group = {vertex}
            remaining.remove(vertex)
            pending = [vertex]
            while pending:
                source = pending.pop()
                neighbors = [v for v in ordered if v in remaining and not independent(source, v, prefix)]
                pending.extend(neighbors)
                group.update(neighbors)
                remaining.difference_update(neighbors)
            components.append(tuple(v for v in ordered if v in group))
        prefix |= layer

    arrows: list[tuple[int, int]] = []
    earlier: frozenset[str] = frozenset()
    for index, block in enumerate(components):
        arrows.extend((i, index) for i, other in enumerate(components[:index])
                      if not independent(other, block, earlier))
        earlier |= frozenset(block)
    return CausalPartitionGraph(tuple(components), tuple(arrows))


@dataclass(frozen=True, slots=True)
class SoftInterventionMAGWitness:
    """A realizing ADMG on the observed vertices and the added transit pairs."""

    graph: AcyclicDirectedBidirectedGraph
    transit_pairs: tuple[_Arrow, ...]


def realize_soft_intervention_mag(
    mag: MaximalAncestralGraph,
    targets: Iterable[_TargetSet],
    comparison_nodes: Iterable[str],
    *,
    max_states: int = 100_000,
) -> SoftInterventionMAGWitness | None:
    """Find a transit witness using Zhou–Kocaoglu (2026), Lemma 5.5.

    Supply one named comparison vertex per pair of distinct regimes, in
    combinations order over the supplied regime sequence. Each comparison
    vertex targets that pair's symmetric difference. Candidate branches add
    bows on observed parent edges before checking exact I-MAG reproduction.
    """
    if not isinstance(mag, MaximalAncestralGraph) or type(max_states) is not int or max_states < 1:
        raise GraphValidationError("realizability requires a MAG and a positive search budget")
    if isinstance(comparison_nodes, (str, bytes, set, frozenset)) or isinstance(
        targets, (str, bytes, set, frozenset),
    ):
        raise GraphValidationError("supply ordered regime and comparison-vertex collections")
    topology = mag.topology
    contexts = normalize_nodes(comparison_nodes)
    if not frozenset(contexts) <= set(topology.nodes):
        raise GraphValidationError("comparison vertices must occur in the MAG")
    observed = tuple(node for node in topology.nodes if node not in contexts)
    positions = node_positions(observed)
    regimes = tuple(normalize_seeds(positions, target) for target in targets)
    if not regimes or len(set(regimes)) != len(regimes):
        raise GraphValidationError("supply one or more distinct regimes")
    if len(contexts) != len(regimes) * (len(regimes) - 1) // 2:
        raise GraphValidationError("supply one comparison vertex for every pair of regimes")
    differences = dict(zip(
        contexts, (a ^ b for a, b in combinations(regimes, 2)), strict=True,
    ))
    neighbors: dict[str, set[str]] = {context: set() for context in contexts}
    for a, _, b, _ in topology.edges:
        if a in neighbors:
            neighbors[a].add(b)
        if b in neighbors:
            neighbors[b].add(a)
    context_arrows: list[_Arrow] = []
    required: list[frozenset[_Arrow]] = []
    for context, direct_targets in differences.items():
        adjacent = neighbors[context]
        if not direct_targets <= adjacent or any(
            vertex in contexts or topology.edge(context, vertex) != (Mark.TAIL, Mark.ARROW)
            for vertex in adjacent
        ):
            return None
        context_arrows.extend((context, vertex) for vertex in direct_targets)
        for destination in adjacent - direct_targets:
            parents = topology.directed_parents(destination) & direct_targets
            if not parents:
                return None
            required.append(frozenset((source, destination) for source in parents))

    directed: list[_Arrow] = []
    bidirected: list[_Arrow] = []
    for a, left, b, right in topology.edges:
        if a in contexts or b in contexts:
            continue
        if left is Mark.ARROW and right is Mark.ARROW:
            bidirected.append((a, b))
        elif left is Mark.TAIL and right is Mark.ARROW:
            directed.append((a, b))
        elif left is Mark.ARROW and right is Mark.TAIL:
            directed.append((b, a))
        else:
            return None

    candidates = tuple(sorted(
        {pair for choices in required for pair in choices},
        key=lambda pair: (positions[pair[0]], positions[pair[1]]),
    ))
    states = 0
    for size in range(len(candidates) + 1):
        for chosen in combinations(candidates, size):
            states += 1
            if states > max_states:
                raise SearchBudgetExceeded("I-MAG realizability exceeded max_states")
            if any(not choices.intersection(chosen) for choices in required):
                continue
            augmented = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
                nodes=topology.nodes, directed=(*directed, *context_arrows),
                bidirected=(*bidirected, *chosen),
            ))
            if admg_to_mag(augmented).topology == topology:
                graph = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
                    nodes=observed, directed=directed, bidirected=(*bidirected, *chosen),
                ))
                return SoftInterventionMAGWitness(graph, chosen)
    return None


@dataclass(frozen=True, slots=True)
class CyclicMarkovGraph:
    """Claassen–Mooij CMAG topology and its marked virtual v-structures."""

    topology: EndpointMarkedGraph
    virtual_v_structures: tuple[_Triple, ...]


def cyclic_markov_graph(graph: DirectedBidirectedGraph | DAG) -> CyclicMarkovGraph:
    """Construct a CMAG for a directed graph by Claassen–Mooij Algorithm 1."""
    topology = graph.topology if isinstance(graph, DAG) else graph
    if not isinstance(topology, DirectedBidirectedGraph) or topology.bidirected:
        raise GraphValidationError("CMAG construction requires a directed graph")
    nodes = topology.nodes
    positions = node_positions(nodes)
    descendants = {vertex: topology.directed_descendants_reflexive(vertex) for vertex in nodes}
    original_parents = {vertex: topology.directed_parents(vertex) for vertex in nodes}
    parents: dict[str, set[str]] = {vertex: set() for vertex in nodes}
    undirected: set[tuple[str, str]] = set()
    cycle_vertices = set()
    for vertex in nodes:
        cyc = original_parents[vertex] & descendants[vertex]
        cluster = {vertex, *cyc}
        if cyc:
            cycle_vertices.add(vertex)
        for member in cluster:
            parents[member].update(original_parents[vertex] - cyc)
        undirected.update(combinations(sorted(cluster, key=positions.__getitem__), 2))
    edges = [(a, Mark.TAIL, b, Mark.TAIL) for a, b in undirected]
    edges.extend((p, Mark.TAIL, v, Mark.ARROW) for v in nodes for p in parents[v])
    marked = EndpointMarkedGraph(nodes=nodes, edges=edges)

    virtual = []
    for middle in nodes:
        if middle not in cycle_vertices:
            continue
        for a, b in combinations(sorted(parents[middle], key=positions.__getitem__), 2):
            if marked.edge(a, b) is not None or {a, b} <= original_parents[middle]:
                continue
            shared_children = topology.directed_children(a) & topology.directed_children(b)
            if all(middle not in descendants[child] for child in shared_children):
                virtual.append((a, middle, b))
    return CyclicMarkovGraph(marked, tuple(virtual))


_ContextDAGs: TypeAlias = Mapping[ContextAssignment, DAG]
_ContextRegime: TypeAlias = Mapping[ContextAssignment, _TargetSet]
_ContextProfile: TypeAlias = tuple[tuple[frozenset[str], frozenset[_Arrow]], ...]


def _context_profiles(
    graphs: _ContextDAGs, regimes: Iterable[_ContextRegime],
) -> Counter[_ContextProfile]:
    if not isinstance(graphs, Mapping) or not graphs:
        raise GraphValidationError("supply minimal context assignments and their DAGs")
    universe: frozenset[str] | None = None
    for context, graph in graphs.items():
        if not isinstance(context, frozenset) or any(
            not isinstance(pair, tuple) or len(pair) != 2
            or any(not isinstance(label, str) or not label for label in pair)
            for pair in context
        ) or not isinstance(graph, DAG):
            raise GraphValidationError("minimal context graphs require fixed assignments and DAGs")
        fixed = frozenset(node for node, _ in context)
        active = frozenset(graph.topology.nodes)
        if len(fixed) != len(context) or fixed & active or (universe is not None and fixed | active != universe):
            raise GraphValidationError("context assignments must fix distinct vertices of the same universe")
        universe = fixed | active

    ordered = tuple(sorted(graphs, key=lambda context: tuple(sorted(context))))
    result: Counter[_ContextProfile] = Counter()
    for regime in regimes:
        if not isinstance(regime, Mapping) or regime.keys() - graphs.keys():
            raise GraphValidationError("each regime must map known contexts to local intervention targets")
        profile = []
        for context in ordered:
            topology = graphs[context].topology
            targets = normalize_seeds(node_positions(topology.nodes), regime.get(context, ()))
            colliders = frozenset((p, v) for p, v in topology.directed if v in targets and p not in targets)
            profile.append((targets, colliders))
        result[tuple(profile)] += 1
    if tuple((frozenset(), frozenset()) for _ in ordered) not in result:
        raise GraphValidationError("supply the empty observational regime")
    return result


def interventional_context_dags_equivalent(
    left: _ContextDAGs,
    right: _ContextDAGs,
    *,
    left_targets: Iterable[_ContextRegime] | None = None,
    right_targets: Iterable[_ContextRegime] | None = None,
) -> bool:
    """Apply Duarte–Solus (2026), Definitions 8–9 and Theorem 10.

    Each regime maps minimal contexts to the children of its intervention
    indicator in the context DAG, including an empty observational regime.
    Callers supply the minimal context DAGs and CS-complete interventions.
    Omitting a regime collection uses the observational regime alone.
    """
    left_profiles = _context_profiles(left, ({},) if left_targets is None else left_targets)
    right_profiles = _context_profiles(right, ({},) if right_targets is None else right_targets)
    return (
        left.keys() == right.keys() and left_profiles == right_profiles
        and all(dag_markov_equivalent(graph, right[context]) for context, graph in left.items())
    )
