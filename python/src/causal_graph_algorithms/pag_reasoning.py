"""Zhang (2008) graphical do-calculus and invariance on no-selection PAGs."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from ._immutable import _ImmutableValue
from ._pag_paths import _connecting_path
from ._validation import node_positions, normalize_seeds
from .endpoint_marked import EndpointEdge, EndpointMarkedGraph, Mark
from .errors import PAGDomainError
from .pag import CausalPAG
from .separator_search import SearchBudgetExceeded
from .visibility import find_directed_edge_visibility_witness


@dataclass(frozen=True, slots=True)
class PAGInvarianceResult(_ImmutableValue):
    """The first failed clause of Zhang's Theorem 30 and its path, if any."""

    violated_clause: Literal[1, 2, 3] | None = None
    connecting_path: tuple[str, ...] = ()

    @property
    def entailed(self) -> bool:
        """Whether the graphical invariance criterion holds."""
        return self.violated_clause is None


@dataclass(frozen=True, slots=True)
class PAGDoCalculusResult(_ImmutableValue):
    """The rule's manipulated graph and a possibly m-connecting path, if any."""

    manipulated_graph: EndpointMarkedGraph
    possibly_connecting_path: tuple[str, ...] = ()

    @property
    def applicable(self) -> bool:
        """Whether the graphical antecedent of the selected rule holds."""
        return not self.possibly_connecting_path


def _count_extensions(limit: int) -> Callable[[], None]:
    if type(limit) is not int or limit < 0:
        raise PAGDomainError("max_path_extensions must be a nonnegative integer")
    extensions = 0

    def count() -> None:
        nonlocal extensions
        if extensions == limit:
            raise SearchBudgetExceeded(f"PAG path search exceeded max_path_extensions={limit}")
        extensions += 1

    return count


def _manipulate(
    pag: CausalPAG, upper: frozenset[str], lower: frozenset[str],
) -> EndpointMarkedGraph:
    topology = pag.topology
    if not upper and not lower:
        return topology
    edges: list[EndpointEdge] = []
    for left, at_left, right, at_right in topology.edges:
        outgoing = None
        if (at_left, at_right) == (Mark.TAIL, Mark.ARROW) and left in lower:
            outgoing = left, right
        elif (at_left, at_right) == (Mark.ARROW, Mark.TAIL) and right in lower:
            outgoing = right, left
        if outgoing is not None:
            if find_directed_edge_visibility_witness(pag, *outgoing) is not None:
                continue
            at_left = at_right = Mark.ARROW
        if (left in upper and at_left is Mark.ARROW) or (right in upper and at_right is Mark.ARROW):
            continue
        edges.append((left, at_left, right, at_right))
    return EndpointMarkedGraph(nodes=topology.nodes, edges=edges)


def manipulate_pag(
    pag: CausalPAG,
    *,
    upper: str | Iterable[str] = (),
    lower: str | Iterable[str] = (),
) -> EndpointMarkedGraph:
    """Apply Zhang's Definition 15, lower manipulation before upper.

    Lower manipulation deletes definitely visible outgoing arrows and turns
    invisible outgoing arrows into bidirected edges. Upper manipulation then
    deletes edges with an arrowhead at an upper target. Visibility is evaluated
    in the input PAG. The result is raw endpoint-marked topology.
    """
    if not isinstance(pag, CausalPAG):
        raise PAGDomainError("manipulation requires a causal PAG proof view")
    positions = node_positions(pag.topology.nodes)
    return _manipulate(pag, normalize_seeds(positions, upper), normalize_seeds(positions, lower))


def check_pag_intervention_invariance(
    pag: CausalPAG,
    *,
    outcomes: str | Iterable[str],
    interventions: str | Iterable[str],
    conditioned_on: str | Iterable[str] = (),
    max_path_extensions: int = 100_000,
) -> PAGInvarianceResult:
    """Check Zhang (2008), Theorem 30, for conditional invariance.

    The input is a no-selection causal PAG. Interventions may overlap the
    conditioning set. The criterion concerns the graphical entailment
    defined in the paper. A failed clause yields a definite m-connecting
    path. The path budget raises ``SearchBudgetExceeded`` on exhaustion.
    """
    if not isinstance(pag, CausalPAG):
        raise PAGDomainError("intervention invariance requires a causal PAG proof view")
    count_extension = _count_extensions(max_path_extensions)
    topology = pag.topology
    positions = node_positions(topology.nodes)
    y = normalize_seeds(positions, outcomes)
    x = normalize_seeds(positions, interventions)
    z = normalize_seeds(positions, conditioned_on)
    if y & (x | z):
        raise PAGDomainError("outcomes must be disjoint from interventions and conditioned_on")
    if not y or not x:
        return PAGInvarianceResult()

    possible_ancestors = topology.possible_ancestors_reflexive(z)

    def not_visibly_outgoing(source: str, neighbor: str) -> bool:
        return topology.edge(source, neighbor) != (Mark.TAIL, Mark.ARROW) or (
            find_directed_edge_visibility_witness(pag, source, neighbor) is None
        )

    def not_into_source(source: str, neighbor: str) -> bool:
        edge = topology.edge(source, neighbor)
        assert edge is not None  # The path search supplies adjacent vertices.
        return edge[0] is not Mark.ARROW

    for source in topology.nodes:
        if source not in x:
            continue
        start = frozenset({source})
        clause: Literal[1, 2, 3] = 2
        given = z
        first_edge = None
        if source in z:
            clause = 1
            given = z - start
            first_edge = not_visibly_outgoing
        elif source not in possible_ancestors:
            clause = 3
            first_edge = not_into_source

        path = _connecting_path(
            topology, start, y, given, count_extension, first_edge=first_edge,
        )
        if path:
            return PAGInvarianceResult(clause, path)
    return PAGInvarianceResult()


def check_pag_do_calculus_rule(
    pag: CausalPAG,
    *,
    rule: Literal[1, 2, 3],
    outcomes: str | Iterable[str],
    interventions: str | Iterable[str],
    conditioned_on: str | Iterable[str] = (),
    baseline_interventions: str | Iterable[str] = (),
    max_path_extensions: int = 100_000,
) -> PAGDoCalculusResult:
    """Test the graphical antecedent of one of Zhang's Theorem 17 rules.

    The disjoint arguments are Y (outcomes), X (variables whose observations
    or actions the rule changes), W (conditions), and U (baseline actions).
    For rule 3, possible ancestry is evaluated after the U-upper manipulation.
    This is the sufficient graphical test using possibly m-connecting paths.
    """
    if not isinstance(pag, CausalPAG):
        raise PAGDomainError("do-calculus requires a causal PAG proof view")
    if type(rule) is not int or rule not in (1, 2, 3):
        raise PAGDomainError("rule must be 1, 2, or 3")
    count_extension = _count_extensions(max_path_extensions)
    positions = node_positions(pag.topology.nodes)
    y = normalize_seeds(positions, outcomes)
    x = normalize_seeds(positions, interventions)
    w = normalize_seeds(positions, conditioned_on)
    u = normalize_seeds(positions, baseline_interventions)
    if any(first & second for first, second in combinations((y, x, w, u), 2)):
        raise PAGDomainError("outcomes, interventions, conditioned_on and baseline_interventions must be disjoint")

    if rule == 2:
        graph = _manipulate(pag, u, x)
    else:
        graph = _manipulate(pag, u, frozenset())
        if rule == 3:
            extra_upper = x - graph.possible_ancestors_reflexive(w)
            if extra_upper:
                graph = _manipulate(pag, u | extra_upper, frozenset())

    path = _connecting_path(graph, x, y, u | w, count_extension, possible=True) if x and y else ()
    return PAGDoCalculusResult(graph, path)
