"""Instrumental-cutset checks and exact covariance-minor evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ._validation import node_positions, normalize_seeds, require_vertex
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG
from .errors import IdentificationDomainError
from .smucler_adjustment import _maximum_vertex_flow


@dataclass(frozen=True, slots=True)
class InstrumentalCutsetCheck:
    """Two unit vertex flows and the original-graph exclusion condition."""

    size: int
    denominator_flow: int
    cut_flow: int
    sources_avoid_outcome_and_siblings: bool

    @property
    def valid(self) -> bool:
        return (
            self.denominator_flow == self.size
            and self.cut_flow < self.size
            and self.sources_avoid_outcome_and_siblings
        )


def check_instrumental_cutset(
    graph: AcyclicDirectedBidirectedGraph | DAG,
    treatment: str,
    outcome: str,
    *,
    sources: str | Iterable[str],
    other_parents: str | Iterable[str] = (),
) -> InstrumentalCutsetCheck:
    """Check a supplied Theorem 5.1 cutset with no known coefficients.

    Kumor–Chen–Bareinboim (2019), Figure 2(b), Theorem 5.1 and Appendix A.1.
    The graph is for an acyclic linear SCM. Both flows have unit vertex
    capacities on the two-copy trek graph. The second query removes the
    target arrow on the right side only. A failed cutset leaves open other
    choices of instruments or identification methods.
    """
    if not isinstance(graph, (AcyclicDirectedBidirectedGraph, DAG)):
        raise IdentificationDomainError("an instrumental cutset requires an acyclic directed-bidirected graph")
    topology = graph.topology
    positions = node_positions(topology.nodes)
    treatment = require_vertex(positions, treatment)
    outcome = require_vertex(positions, outcome)
    parent_set = {parent for parent, child in topology.directed if child == outcome}
    if treatment not in parent_set:
        raise IdentificationDomainError("the target coefficient requires a treatment-to-outcome arrow")
    fixed = normalize_seeds(positions, other_parents)
    instruments = normalize_seeds(positions, sources)
    if not fixed <= parent_set - {treatment} or len(instruments) != len(fixed) + 1:
        raise IdentificationDomainError("use other outcome parents and one more source than fixed parents")

    blocked = {outcome} | topology.bidirected_neighbors(outcome)
    forbidden = topology.directed_ancestors_reflexive(instruments) & blocked
    start, end = "source", "sink"
    left = {v: f"L:{i}" for v, i in positions.items()}
    right = {v: f"R:{i}" for v, i in positions.items()}
    nodes = (start, *left.values(), *right.values(), end)
    adjacency: dict[str, set[str]] = {v: set() for v in nodes}
    for a, b in topology.directed:
        adjacency[left[b]].add(left[a])
        adjacency[right[a]].add(right[b])
    for a, b in topology.bidirected:
        adjacency[left[a]].add(right[b])
        adjacency[left[b]].add(right[a])
    for v in topology.nodes:
        adjacency[left[v]].add(right[v])
    adjacency[start].update(left[v] for v in instruments)
    for v in fixed | {treatment}:
        adjacency[right[v]].add(end)
    denominator, _ = _maximum_vertex_flow(nodes, adjacency, start, end)
    adjacency[right[treatment]].remove(end)
    adjacency[right[treatment]].remove(right[outcome])
    adjacency[right[outcome]].add(end)
    after_cut, _ = _maximum_vertex_flow(nodes, adjacency, start, end)
    return InstrumentalCutsetCheck(len(instruments), denominator, after_cut, not forbidden)


def _determinant(rows: list[list[Fraction]]) -> Fraction:
    value = Fraction(1)
    for j in range(len(rows)):
        pivot = next((i for i in range(j, len(rows)) if rows[i][j]), None)
        if pivot is None:
            return Fraction(0)
        if pivot != j:
            rows[j], rows[pivot] = rows[pivot], rows[j]
            value = -value
        diagonal = rows[j][j]
        value *= diagonal
        for i in range(j + 1, len(rows)):
            multiplier = rows[i][j] / diagonal
            for column in range(j + 1, len(rows)):
                rows[i][column] -= multiplier * rows[j][column]
    return value


def instrumental_cutset_minor_ratio(
    fixed_columns: Sequence[Sequence[int | Fraction]],
    treatment_column: Sequence[int | Fraction],
    outcome_column: Sequence[int | Fraction],
) -> Fraction:
    """Evaluate the final-column determinant ratio on exact population moments.

    Entries in every column use the same ordered instruments. The outcome
    column may be the auxiliary outcome covariance after subtracting known
    effects. Causal interpretation requires a valid cutset and model
    assumptions; the evaluator checks the denominator at the supplied values.
    """
    columns = (*fixed_columns, treatment_column, outcome_column)
    width = len(fixed_columns) + 1
    if any(len(column) != width for column in columns):
        raise IdentificationDomainError("covariance minors must be square with the same fixed columns")
    if any(type(entry) not in (int, Fraction) for column in columns for entry in column):
        raise IdentificationDomainError("covariances must be exact integers or fractions")
    rows = [[Fraction(entry) for entry in row] for row in zip(*columns, strict=True)]
    denominator = _determinant([row[:-1] for row in rows])
    if not denominator:
        raise IdentificationDomainError("the instrumental cutset denominator is zero")
    numerator = _determinant([row[:-2] + row[-1:] for row in rows])
    return numerator / denominator
