"""Two-stage causal discovery with hard interventions in simple SCMs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from ._validation import node_positions, normalize_seeds
from .conditional_independence import CIDomainError, CIStatement
from .directed_bidirected import DirectedBidirectedGraph
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .sigma_separation import _directed_components


class InterventionalCIOracle(Protocol):
    """Return exact CI in the regime on the given graph-ordered target tuple.

    The empty target tuple is observational. True means independence. Under
    the paper's assumptions the answers agree with d- or σ-separation in
    each regime. A hard intervention independently randomizes its targets
    with full support.
    """

    def __call__(self, targets: tuple[str, ...], statement: CIStatement, /) -> bool: ...


@dataclass(frozen=True, slots=True)
class CyclicReachability:
    """Stage 1 graph H with the learned directed reachability and SCCs.

    H includes all true arrows under the oracle and skeleton assumptions.
    Additional arrows can connect a vertex to a descendant.
    """

    reachability_graph: DirectedBidirectedGraph
    components: tuple[tuple[str, ...], ...] = field(init=False)

    def __post_init__(self) -> None:
        graph = self.reachability_graph
        if not isinstance(graph, DirectedBidirectedGraph) or graph.bidirected:
            raise GraphValidationError("reachability requires a directed graph")
        labels = _directed_components(graph)
        groups: dict[str, list[str]] = {}
        for vertex in graph.nodes:
            groups.setdefault(labels[vertex], []).append(vertex)
        object.__setattr__(self, "components", tuple(tuple(group) for group in groups.values()))


def _undirected_pairs(skeleton: EndpointMarkedGraph) -> tuple[tuple[str, str], ...]:
    if not isinstance(skeleton, EndpointMarkedGraph) or any(
        left_mark is not Mark.TAIL or right_mark is not Mark.TAIL
        for _, left_mark, _, right_mark in skeleton.edges
    ):
        raise GraphValidationError("provide an undirected skeleton supergraph")
    return tuple((left, right) for left, _, right, _ in skeleton.edges)


def plan_colored_interventions(
    skeleton: EndpointMarkedGraph, *, coloring: Mapping[str, int] | None = None,
) -> tuple[tuple[str, ...], ...]:
    """Plan the Proposition 27 batch on a supergraph of the true skeleton.

    By default, greedy coloring follows the declared vertex order. A
    supplied proper integer coloring is numbered in increasing color order
    for the binary construction. Each bit contributes two complementary
    sets. A complete graph is a valid input when the skeleton is unknown.
    """
    pairs = _undirected_pairs(skeleton)
    if coloring is None:
        neighbors: dict[str, set[str]] = {vertex: set() for vertex in skeleton.nodes}
        for left, right in pairs:
            neighbors[left].add(right)
            neighbors[right].add(left)
        colors: dict[str, int] = {}
        for vertex in skeleton.nodes:
            used = {colors[v] for v in neighbors[vertex] if v in colors}
            colors[vertex] = next(c for c in range(1, len(used) + 2) if c not in used)
    else:
        if not isinstance(coloring, Mapping) or set(coloring) != set(skeleton.nodes):
            raise GraphValidationError("coloring must contain exactly the graph vertices")
        if any(type(color) is not int for color in coloring.values()):
            raise GraphValidationError("color labels must be integers")
        if any(coloring[left] == coloring[right] for left, right in pairs):
            raise GraphValidationError("adjacent vertices must have different colors")
        codes = {color: i for i, color in enumerate(sorted(set(coloring.values())), 1)}
        colors = {vertex: codes[coloring[vertex]] for vertex in skeleton.nodes}

    color_count = len(set(colors.values()))
    return tuple(
        tuple(vertex for vertex in skeleton.nodes if bool(colors[vertex] & (1 << bit)) == value)
        for bit in range(max(0, color_count - 1).bit_length())
        for value in (True, False)
    )


def _normalize_targets(
    nodes: tuple[str, ...], targets: Iterable[str | Iterable[str]],
) -> tuple[tuple[str, ...], ...]:
    if isinstance(targets, (str, bytes)):
        raise GraphValidationError("provide a collection of intervention target sets")
    positions = node_positions(nodes)
    try:
        return tuple(dict.fromkeys(
            tuple(sorted(normalize_seeds(positions, target), key=positions.__getitem__))
            for target in targets
        ))
    except TypeError as error:
        raise GraphValidationError("intervention target sets must be iterable") from error


def _independent(
    oracle: InterventionalCIOracle, targets: tuple[str, ...],
    left: str, right: str, given: Iterable[str] = (),
) -> bool:
    answer = oracle(targets, CIStatement(left, right, given))
    if type(answer) is not bool:
        raise CIDomainError("an exact CI oracle must return bool, not a score or unknown")
    return answer


def learn_cyclic_reachability(
    skeleton: EndpointMarkedGraph, targets: Iterable[str | Iterable[str]],
    oracle: InterventionalCIOracle,
) -> CyclicReachability:
    """Learn reachability with Mokhtarian et al. (2023), Algorithm 1.

    The supplied undirected graph must contain the true skeleton of the
    fully observed simple SCM. The batch must separate its edges in both
    orders. Use `plan_colored_interventions` or supply another such batch.
    """
    pairs = _undirected_pairs(skeleton)
    batch = _normalize_targets(skeleton.nodes, targets)
    if not callable(oracle):
        raise CIDomainError("provide an exact interventional CI oracle")

    arrows = tuple(edge for left, right in pairs for edge in ((left, right), (right, left)))
    regimes = [(target, set(target)) for target in batch]
    if any(
        not any(left in intervened and right not in intervened for _, intervened in regimes)
        for left, right in arrows
    ):
        raise GraphValidationError("the intervention batch must separate each edge in both orders")

    learned: set[tuple[str, str]] = set()
    for target, intervened in regimes:
        for left, right in arrows:
            # Targets have no incoming arrows and are randomized independently.
            if left in intervened and right not in intervened and not _independent(
                oracle, target, left, right
            ):
                learned.add((left, right))
    return CyclicReachability(DirectedBidirectedGraph(nodes=skeleton.nodes, directed=learned))


def plan_lifted_interventions(reachability: CyclicReachability) -> tuple[tuple[str, ...], ...]:
    """Plan the Proposition 36 batch from the learned SCCs.

    At each index, target the other members of every component that has
    a member at that index. Singleton-only components together yield one
    observational regime. That regime can distinguish direct arrows from
    descendant shortcuts when the supplied skeleton is only a supergraph.
    """
    if not isinstance(reachability, CyclicReachability):
        raise GraphValidationError("provide the stage-one reachability result")
    components = reachability.components
    batch: list[tuple[str, ...]] = []
    for index in range(max(map(len, components), default=0)):
        include = {
            vertex
            for component in components if index < len(component)
            for position, vertex in enumerate(component) if position != index
        }
        batch.append(tuple(vertex for vertex in reachability.reachability_graph.nodes if vertex in include))
    return tuple(batch)


def learn_cyclic_graph(
    reachability: CyclicReachability, targets: Iterable[str | Iterable[str]],
    oracle: InterventionalCIOracle,
) -> DirectedBidirectedGraph:
    """Recover the directed graph with Mokhtarian et al. (2023), Algorithm 2.

    Supply a lifted batch, for example `plan_lifted_interventions(reachability)`.
    Within each SCC, every vertex must be left unmanipulated in some regime
    targeting all the other members. Stage 2 also queries conditional
    independence between a vertex and its ancestors outside that SCC.
    """
    if not isinstance(reachability, CyclicReachability):
        raise GraphValidationError("provide the stage-one reachability result")
    if not callable(oracle):
        raise CIDomainError("provide an exact interventional CI oracle")

    graph = reachability.reachability_graph
    batch = _normalize_targets(graph.nodes, targets)
    regimes = [(target, set(target)) for target in batch]
    witnesses: dict[str, tuple[str, ...]] = {}
    for component in reachability.components:
        members = set(component)
        for vertex in component:
            others = members - {vertex}
            target = next((target for target, selected in regimes if selected & members == others), None)
            if target is None:
                raise GraphValidationError(f"the batch lacks a lifted intervention for {vertex!r}")
            witnesses[vertex] = target

    parents: list[tuple[str, str]] = []
    for component in reachability.components:
        for vertex in component:
            target = witnesses[vertex]
            outside = graph.directed_ancestors_reflexive(vertex).difference(component)
            for member in component:
                if member != vertex and not _independent(oracle, target, vertex, member):
                    parents.append((member, vertex))
            for ancestor in graph.nodes:
                if ancestor in outside and not _independent(
                    oracle, target, vertex, ancestor, outside - {ancestor}
                ):
                    parents.append((ancestor, vertex))
    return DirectedBidirectedGraph(nodes=graph.nodes, directed=parents)
