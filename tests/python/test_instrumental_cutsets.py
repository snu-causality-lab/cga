from fractions import Fraction

import pytest

from causal_graph_algorithms.directed_bidirected import AcyclicDirectedBidirectedGraph, DirectedBidirectedGraph
from causal_graph_algorithms.errors import IdentificationDomainError
from causal_graph_algorithms.instrumental_cutsets import check_instrumental_cutset, instrumental_cutset_minor_ratio


def _figure_2b(additional_arrows=()):
    return AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=("z1", "z2", "w", "x1", "x2", "x3", "y"),
        directed=(
            ("z1", "w"), ("z2", "w"), ("z1", "x1"), ("w", "x2"), ("w", "x3"),
            ("x1", "y"), ("x2", "y"), ("x3", "y"), *additional_arrows,
        ),
        bidirected=(("w", "y"), ("x1", "y"), ("x2", "y"), ("x3", "y")),
    ))


def test_kumor_figure_2b_checked_cutset():
    result = check_instrumental_cutset(_figure_2b(), "x1", "y", sources=("z1", "z2"), other_parents="x2")
    assert result.valid
    assert (result.denominator_flow, result.cut_flow) == (2, 1)
    competing = check_instrumental_cutset(
        _figure_2b((("z2", "x3"),)), "x1", "y", sources=("z1", "z2"), other_parents="x2",
    )
    assert not competing.valid
    assert competing.cut_flow == 2


def test_kumor_source_half_trek_side_condition():
    graph = AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=("z", "w", "x", "y"),
        directed=(("w", "z"), ("z", "x"), ("x", "y")),
        bidirected=(("w", "y"),),
    ))
    result = check_instrumental_cutset(graph, "x", "y", sources="z")
    assert not result.valid
    assert not result.sources_avoid_outcome_and_siblings


def test_kumor_covariance_ratio_replays_exact_linear_scm():
    # Independent standard noises drive these linear forms in z1,z2,w,x1,x2,x3,y order.
    # y has covariance 1/10 with each of the four specified sibling noises.
    # Its disturbance correlations do not change the z1/z2 covariance columns.
    sources = (0, 1)
    x1 = (1, 0, 0, 1, 0, 0, 0)
    x2 = (1, 1, 1, 0, 1, 0, 0)
    x3 = (1, 1, 1, 0, 0, 1, 0)
    residual = (0, 0, Fraction(1, 10), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10), 1)
    y = tuple(2 * a + 3 * b + 5 * c + e for a, b, c, e in zip(x1, x2, x3, residual, strict=True))
    columns = [tuple(row[i] for i in sources) for row in (x2, x1, y)]
    assert columns == [(1, 1), (1, 0), (10, 8)]
    assert instrumental_cutset_minor_ratio([columns[0]], columns[1], columns[2]) == 2
    with pytest.raises(IdentificationDomainError, match="zero"):
        instrumental_cutset_minor_ratio([columns[0]], columns[0], columns[2])
