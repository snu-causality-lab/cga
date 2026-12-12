from itertools import combinations
from random import Random

import pytest

from causal_graph_algorithms import (
    CPDAG,
    DAG,
    DirectedBidirectedGraph,
    EndpointMarkedGraph,
    GraphValidationError,
    Mark,
    dag_interventional_essential_graph,
)
from causal_graph_algorithms.active_design import PerfectInterventionState
from causal_graph_algorithms.meek_separators import find_meek_separator, search_target_arrows


def _feedback(dag, targets):
    target, = targets
    return tuple((u, v) for u, v in dag.topology.directed if target in (u, v))


def _largest_undirected_component(topology):
    remaining = [{v} for v in topology.nodes]
    for u, umark, v, vmark in topology.edges:
        if umark is vmark is Mark.TAIL:
            a = next(block for block in remaining if u in block)
            b = next(block for block in remaining if v in block)
            if a is not b:
                a.update(b)
                remaining.remove(b)
    return max(map(len, remaining), default=0)


def test_shiragur_zhang_uhler_figure_4_separates_certificate_from_probes():
    vertices = ("1", "2", "3", "4")
    dag = DAG.from_graph(DirectedBidirectedGraph(nodes=vertices, directed=combinations(vertices, 2)))
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(dag))
    history = []

    def oracle(targets):
        history.append(targets)
        return _feedback(dag, targets)

    result = find_meek_separator(state, oracle, rng=Random(14))
    assert tuple(history) == (("1",), ("4",), ("2",))
    assert result.probes == ("1", "4", "2")
    assert result.separator == ("2",)
    alone = dag_interventional_essential_graph(dag, ((), *result.separator))
    assert _largest_undirected_component(alone.topology) == 2
    assert result.state.dag_count == 1


@pytest.mark.parametrize("root", ("a", "b", "c", "d"))
def test_meek_certificate_halves_path_components_for_any_root(root):
    labels = tuple("abcd")
    root_pos = labels.index(root)
    arrows = tuple((b, a) if i < root_pos else (a, b)
                   for i, (a, b) in enumerate(zip(labels, labels[1:])))
    truth = DAG.from_graph(DirectedBidirectedGraph(nodes=labels, directed=arrows))
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(truth))
    result = find_meek_separator(state, lambda v: _feedback(truth, v), rng=Random(0))
    assert 1 <= len(result.separator) <= 2
    assert set(result.separator) <= set(result.probes)
    certificate = dag_interventional_essential_graph(truth, ((), *result.separator))
    assert _largest_undirected_component(certificate.topology) <= len(labels) // 2


def test_meek_subset_search_skips_components_without_unresolved_requested_edges():
    truth = DAG.from_text("a -> b -> c; d -> e")
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(truth))
    result = search_target_arrows(state, [("e", "d")], lambda v: _feedback(truth, v), rng=Random(1))
    assert result.orientations == (("d", "e"),)
    assert set(result.probes) <= {"d", "e"}
    assert result.state.essential_graph.topology.edge("a", "b") == (Mark.TAIL, Mark.TAIL)


def test_meek_separator_rejects_incomplete_feedback():
    graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("a --- b; b --- c"))
    state = PerfectInterventionState.from_cpdag(graph)
    with pytest.raises(GraphValidationError, match="inconsistent"):
        find_meek_separator(state, lambda _: (), rng=Random(0))
    with pytest.raises(GraphValidationError, match="skeleton"):
        search_target_arrows(state, [("a", "c")], lambda _: ())
