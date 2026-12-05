"""Graphical conditional IV checks and bounds for a binary instrumental law."""

from collections.abc import Iterable
from fractions import Fraction

from .._validation import node_positions, normalize_seeds, require_vertex
from ..directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from ..separation import m_separated


class IncompatibleBinaryIVLawError(ValueError):
    """The supplied conditional laws violate a binary IV inequality."""


def linear_iv_sufficient_condition(
    graph: DAG | AcyclicDirectedBidirectedGraph,
    *,
    instrument: str,
    treatment: str,
    outcome: str,
    controls: str | Iterable[str] = (),
) -> bool:
    """Check one conditional instrument's graphical sufficient conditions.

    The criterion applies to a compatible linear SEM. The instrument and
    controls must precede the treatment in the sense of nondescendancy.
    A nonzero partial covariance of treatment and instrument is a separate
    statistical premise for interpreting the population 2SLS coefficient.
    """
    if not isinstance(graph, (DAG, AcyclicDirectedBidirectedGraph)):
        raise ValueError("the conditional IV check requires a validated DAG or ADMG")
    topology = graph.topology
    positions = node_positions(topology.nodes)
    roles = {require_vertex(positions, role) for role in (instrument, treatment, outcome)}
    if len(roles) != 3:
        raise ValueError("instrument, treatment, and outcome must be distinct")
    given = normalize_seeds(positions, controls)
    if given & roles:
        raise ValueError("controls must be disjoint from the instrument, treatment, and outcome")
    if topology.directed_descendants_reflexive(treatment) & (given | {instrument}):
        return False
    if m_separated(graph, instrument, treatment, given):
        return False

    outcome_ancestors = topology.directed_ancestors_reflexive(outcome)
    reduced = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=topology.nodes,
        directed=((source, target) for source, target in topology.directed
                  if source != treatment or target not in outcome_ancestors),
        bidirected=topology.bidirected,
    ))
    return m_separated(reduced, instrument, outcome, given)


_BinaryTable = tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]


def _probability_table(table: Iterable[Iterable[int | Fraction]]) -> _BinaryTable:
    try:
        rows = tuple(tuple(row) for row in table)
    except TypeError as error:
        raise ValueError("each conditional probability table must be 2 by 2") from error
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        raise ValueError("each conditional probability table must be 2 by 2")
    cells = rows[0] + rows[1]
    if any(isinstance(cell, bool) or not isinstance(cell, (int, Fraction)) or cell < 0
           for cell in cells):
        raise ValueError("probability cells must be nonnegative int or Fraction values")
    if sum(cells) != 1:
        raise ValueError("each conditional probability table must sum to 1")
    a, b, c, d = map(Fraction, cells)
    return (a, b), (c, d)


def _lower_ate(given_zero: _BinaryTable, given_one: _BinaryTable) -> Fraction:
    # In the paper p_yaz indexes outcome first, then treatment and instrument.
    (p000, p100), (p010, p110) = given_zero
    (p001, p101), (p011, p111) = given_one
    return max(
        p000 + p111 - 1,
        p001 + p111 - 1,
        p110 + p001 - 1,
        p000 + p110 - 1,
        2 * p000 + p110 + p101 + p111 - 2,
        p000 + 2 * p110 + p001 + p011 - 2,
        p100 + p110 + 2 * p001 + p111 - 2,
        p000 + p010 + p001 + 2 * p111 - 2,
    )


def binary_iv_ate_bounds(
    given_zero: Iterable[Iterable[int | Fraction]],
    given_one: Iterable[Iterable[int | Fraction]],
) -> tuple[Fraction, Fraction]:
    """Return the sharp Balke–Pearl bounds for E[Y(1) - Y(0)].

    Each argument is the probability table for (treatment, outcome) at one
    instrument level, with rows for treatment and columns for outcome. The
    model assumes instrument independence and outcome exclusion and allows
    arbitrary compliance. Incompatible laws raise IncompatibleBinaryIVLawError.
    """
    zero = _probability_table(given_zero)
    one = _probability_table(given_one)
    if any(zero[a][y] + one[a][1 - y] > 1 for a in (0, 1) for y in (0, 1)):
        raise IncompatibleBinaryIVLawError("the conditional laws violate a binary IV inequality")

    # Relabelling Y as 1 - Y negates the ATE and exchanges the endpoints.
    reflected_zero = (zero[0][::-1], zero[1][::-1])
    reflected_one = (one[0][::-1], one[1][::-1])
    return _lower_ate(zero, one), -_lower_ate(reflected_zero, reflected_one)
