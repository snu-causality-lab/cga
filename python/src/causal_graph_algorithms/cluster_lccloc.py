"""Exact-oracle LC-CLOC skeleton, unshielded CI contrasts, and R0.

Anand et al. (NeurIPS 2026), Algorithm 1, https://causalai.net/r149.pdf.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import combinations
from types import MappingProxyType
from typing import Literal, TypeAlias

from .cluster_dag import ClusterPartition
from .conditional_independence import CIDomainError, CIOracle, CIStatement
from .endpoint_marked import EndpointMarkedGraph, Mark
from .oracle_skeleton_search import reduced_pc_oracle_skeleton
from .separator_search import SearchBudgetExceeded

LCCLOCArcKind: TypeAlias = Literal[
    "marginally_connecting", "conditionally_connecting", "never_connecting"
]
_Pair: TypeAlias = tuple[str, str]
_Triplet: TypeAlias = tuple[str, str, str]
_Separator: TypeAlias = tuple[str, ...]
_Test: TypeAlias = Callable[[str, str, _Separator], bool]


@dataclass(frozen=True, slots=True)
class LCCLOCIndependenceArc:
    """The common AR1–AR3 CI contrast across all minimal separators.

    The contrast can reflect a path outside the named triplet.
    """

    left: str
    middle: str
    right: str
    kind: LCCLOCArcKind


@dataclass(frozen=True, slots=True)
class LCCLOCResult:
    """Partial cluster graph and the exact observational contrasts behind it.

    Pair and triplet endpoints follow partition order. ``separating_sets``
    records the first separator in increasing size and then partition order.
    ``ambiguous_triplets`` gives the classifications from disagreeing minimal
    separators. ``oracle_queries`` counts distinct calls to the supplied oracle.
    """

    graph: EndpointMarkedGraph
    separating_sets: Mapping[_Pair, _Separator]
    independence_arcs: tuple[LCCLOCIndependenceArc, ...]
    ambiguous_triplets: Mapping[_Triplet, frozenset[LCCLOCArcKind]]
    oracle_queries: int


def _minimal_separators(
    left: str, right: str, pool: _Separator, first: _Separator, test: _Test,
) -> list[_Separator]:
    # Search in cardinality order. Prune supersets of known separators even
    # when conditioning on such a superset could reopen a path.
    minimal = [first]
    known = [frozenset(first)]
    if not first:
        return minimal

    def visit(given: _Separator, start: int, remaining: int) -> None:
        given_set = frozenset(given)
        if any(separator <= given_set for separator in known):
            return
        if remaining == 0:
            if test(left, right, given):
                minimal.append(given)
                known.append(given_set)
            return
        for index in range(start, len(pool) - remaining + 1):
            visit((*given, pool[index]), index + 1, remaining - 1)

    for size in range(len(first), len(pool) + 1):
        visit((), 0, size)
    return minimal


def _arc_kinds(
    left: str, middle: str, right: str, separators: list[_Separator], test: _Test,
) -> frozenset[LCCLOCArcKind]:
    kinds: set[LCCLOCArcKind] = set()
    for given in separators:
        if middle in given:
            kinds.add("marginally_connecting")
        elif test(left, right, (*given, middle)):
            kinds.add("never_connecting")
        else:
            kinds.add("conditionally_connecting")
    return frozenset(kinds)


def learn_lccloc(
    partition: ClusterPartition, oracle: CIOracle, *, max_queries: int = 100_000,
) -> LCCLOCResult:
    """Run the supported oracle steps of Anand et al. (NeurIPS 2026), Algorithm 1.

    The oracle accepts a ``CIStatement`` over cluster labels. ``True`` means
    conditional independence between the corresponding sets of microvariables.
    The caller supplies the paper's assumptions of an admissible partition,
    faithfulness to an ADMG, and absence of selection bias.

    The search recovers the exact CI skeleton. AR1–AR3 classifications can
    depend on the choice of minimal separator, so they are recorded as
    observational contrasts and reported separately when they disagree.
    R0 orients the two arrowheads at a singleton center with an agreed
    conditionally-connecting contrast. The output is a partial result for
    which shielded arcs, path annotations, and R1–R8 are unresolved.

    The global conditioning search is exponential in the number of clusters.
    An exhausted budget raises ``SearchBudgetExceeded``.
    """
    if not isinstance(partition, ClusterPartition):
        raise CIDomainError("LC-CLOC requires a ClusterPartition")
    if not callable(oracle):
        raise CIDomainError("a callable CI oracle is required")
    if type(max_queries) is not int or max_queries < 0:
        raise CIDomainError("max_queries must be a nonnegative integer")

    answers: dict[CIStatement, bool] = {}

    def ask(statement: CIStatement, /) -> bool:
        if statement not in answers:
            if len(answers) >= max_queries:
                raise SearchBudgetExceeded(f"LC-CLOC exceeded max_queries={max_queries}")
            answer = oracle(statement)
            if type(answer) is not bool:
                raise CIDomainError("an exact CI oracle must return bool")
            answers[statement] = answer
        return answers[statement]

    def test(left: str, right: str, given: _Separator) -> bool:
        return ask(CIStatement(left, right, given))

    clusters = partition.clusters
    skeleton = reduced_pc_oracle_skeleton(
        clusters, ask, max_conditioning_size=max(0, len(clusters) - 2), max_queries=max_queries,
    )
    adjacent: dict[str, set[str]] = {cluster: set() for cluster in clusters}
    for left, _, right, _ in skeleton.skeleton.edges:
        adjacent[left].add(right)
        adjacent[right].add(left)
    separating_sets = {
        (left, right): skeleton.separating_sets[pair]
        for left, right in combinations(clusters, 2)
        if (pair := frozenset((left, right))) in skeleton.separating_sets
    }

    arcs: list[LCCLOCIndependenceArc] = []
    ambiguous: dict[_Triplet, frozenset[LCCLOCArcKind]] = {}
    arrowheads: set[_Pair] = set()
    for (left, right), first in separating_sets.items():
        centers = adjacent[left] & adjacent[right]
        if not centers:
            continue
        pool = tuple(cluster for cluster in clusters if cluster not in (left, right))
        minimal = _minimal_separators(left, right, pool, first, test)
        for middle in clusters:
            if middle not in centers:
                continue
            kinds = _arc_kinds(left, middle, right, minimal, test)
            if len(kinds) != 1:
                ambiguous[left, middle, right] = kinds
                continue
            kind, = kinds
            arcs.append(LCCLOCIndependenceArc(left, middle, right, kind))
            if kind == "conditionally_connecting" and len(partition.members[middle]) == 1:
                # If the singleton were already ancestral to either endpoint
                # or separator, conditioning it would only remove a vertex
                # from the same ancestral augmented graph.
                arrowheads.update(((left, middle), (right, middle)))

    graph = EndpointMarkedGraph(nodes=clusters, edges=(
        (left, Mark.ARROW if (right, left) in arrowheads else Mark.CIRCLE,
         right, Mark.ARROW if (left, right) in arrowheads else Mark.CIRCLE)
        for left, _, right, _ in skeleton.skeleton.edges
    ))
    return LCCLOCResult(
        graph, MappingProxyType(separating_sets), tuple(arcs),
        MappingProxyType(ambiguous), len(answers),
    )
