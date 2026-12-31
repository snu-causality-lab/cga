from __future__ import annotations

from itertools import permutations

import pytest

from causal_graph_algorithms.conditional_independence import CIDomainError, CIStatement, SeparationCIOracle
from causal_graph_algorithms.directed_bidirected import DAG, DirectedBidirectedGraph
from causal_graph_algorithms.endpoint_marked import Mark
from causal_graph_algorithms import (
    LOADDomainError,
    load_amenable,
    load_local_amenability_test,
    load_modified_forbidden_projection,
    load_optimal_adjustment_set,
)
from causal_graph_algorithms.equivalence import dag_markov_equivalent
from causal_graph_algorithms.pdag import CPDAG, PDAG, find_consistent_dag_extension

from .dag_adjustment_oracles import all_dags, causal_nodes, descendant


def _amenable_for_every_path(graph: CPDAG, treatment: str, outcome: str) -> bool:
    """Literal simple-path oracle for Lemma 4.3, independent of CI."""
    raw = graph.topology

    def onwards(path: tuple[str, ...]) -> bool:
        if path[-1] == outcome:
            return raw.edge(path[0], path[1]) == (Mark.TAIL, Mark.TAIL)
        return any(
            onwards((*path, vertex))
            for vertex in raw.nodes
            if vertex not in path and raw.edge(path[-1], vertex)
            in ((Mark.TAIL, Mark.TAIL), (Mark.TAIL, Mark.ARROW))
        )

    return not onwards((treatment,))


def test_algorithm_2_queries_only_sibling_parents_and_treatment() -> None:
    # S--T, with two common compelled parents and a separate collider at Y.
    # Each path from S to Y meets a conditioned noncollider among P, Q, T.
    dag = DAG.from_text("P --> S --> T --> Y; Q --> S; P --> T; Q --> T; U --> Y")
    graph = CPDAG.from_dag(dag)
    assert graph.topology.edge("S", "T") == (Mark.TAIL, Mark.TAIL)
    seen: list[CIStatement] = []

    def oracle(query: CIStatement) -> bool:
        seen.append(query)
        return SeparationCIOracle(dag)(query)

    assert load_local_amenability_test(graph, treatment="T", outcome="Y", sibling="S", oracle=oracle)
    assert seen == [CIStatement("S", "Y", ("P", "Q", "T"))]
    assert _amenable_for_every_path(graph, "T", "Y")
    assert load_amenable(graph, treatment="T", outcome="Y")


def test_sibling_start_stays_open_beyond_conditioned_treatment() -> None:
    # X--S-->A-->Y is a possibly directed path with an undirected first edge.
    dag = DAG.from_text("X --> S --> A --> Y; I --> A; P --> Y")
    graph = CPDAG.from_dag(dag)
    assert graph.topology.edge("X", "S") == (Mark.TAIL, Mark.TAIL)
    assert not load_local_amenability_test(
        graph, treatment="X", outcome="Y", sibling="S", oracle=SeparationCIOracle(dag),
    )
    assert not _amenable_for_every_path(graph, "X", "Y")
    assert not load_amenable(graph, treatment="X", outcome="Y")
    with pytest.raises(LOADDomainError, match="amenable"):
        load_modified_forbidden_projection(graph, treatment="X", outcome="Y")


def test_endpoint_cases_do_not_ask_an_illegal_ci_query() -> None:
    graph = CPDAG.from_dag(DAG.from_text("X --> Y"))

    def unused(_: CIStatement) -> bool:
        pytest.fail("adjacent or unreachable outcomes should not trigger a CI query")

    assert not load_local_amenability_test(
        graph, treatment="X", outcome="Y", sibling="Y", oracle=unused,
    )
    # V is an adjacent sibling distinct from Y in this undirected chain.
    chain = CPDAG.from_dag(DAG.from_text("X --> V --> Y"))
    assert not load_local_amenability_test(
        chain, treatment="X", outcome="Y", sibling="V", oracle=unused,
    )
    # Although S neighbors Y, Y is a definite ancestor of X, not a possible descendant.
    reverse = CPDAG.from_dag(DAG.from_text("Y --> S --> X; Y --> X; P --> S; P --> X"))
    assert reverse.topology.edge("S", "X") == (Mark.TAIL, Mark.TAIL)
    assert _amenable_for_every_path(reverse, "X", "Y")
    assert load_amenable(reverse, treatment="X", outcome="Y", oracle=unused)
    with pytest.raises(LOADDomainError, match="possible descendant"):
        load_optimal_adjustment_set(reverse, treatment="X", outcome="Y")


def test_modified_projection_removes_extra_possible_descendants_without_changing_oset() -> None:
    # T--S and T--R are branches that cannot lead to Y except through T.
    # Marginalizing M replaces T-->M-->Y and D-->M-->Y by T-->Y and D-->Y.
    dag = DAG.from_text("S --> T --> M --> Y; D --> M; P --> Y; T --> R; A --> B")
    graph = CPDAG.from_dag(dag)
    projected = load_modified_forbidden_projection(graph, treatment="T", outcome="Y")
    assert set(projected.topology.nodes) == {"T", "Y", "D", "P", "A", "B"}
    assert projected.topology.directed_parents("Y") == {"T", "D", "P"}
    assert projected.topology.edge("A", "B") == (Mark.TAIL, Mark.TAIL)
    assert set(load_optimal_adjustment_set(graph, treatment="T", outcome="Y")) == {"D", "P"}


def test_malformed_sibling_and_oracle_are_rejected() -> None:
    graph = CPDAG.from_dag(DAG.from_text("X --> S --> A --> Y; I --> A; P --> Y"))
    with pytest.raises(LOADDomainError, match="sibling"):
        load_local_amenability_test(
            graph, treatment="X", outcome="Y", sibling="A", oracle=lambda _: True,
        )
    with pytest.raises(CIDomainError, match="bool"):
        load_amenable(graph, treatment="X", outcome="Y", oracle=lambda _: 1)  # type: ignore[arg-type]


def test_author_readme_identifiable_and_nonamenable_oracle_examples() -> None:
    # Two exact-oracle examples from https://github.com/matyasch/load#examples.
    common = (("0", "1"), ("1", "2"), ("4", "1"), ("3", "0"), ("3", "2"))
    labels = ("0", "1", "2", "3", "4")
    identifiable = CPDAG.from_dag(DAG.from_graph(DirectedBidirectedGraph(
        nodes=labels, directed=(*common, ("4", "0")),
    )))
    assert _amenable_for_every_path(identifiable, "0", "2")
    assert load_amenable(identifiable, treatment="0", outcome="2")
    assert set(load_optimal_adjustment_set(identifiable, treatment="0", outcome="2")) == {"3", "4"}
    projected = load_modified_forbidden_projection(identifiable, treatment="0", outcome="2")
    assert isinstance(projected, PDAG)
    assert projected.topology.edge("0", "2") == (Mark.TAIL, Mark.ARROW)
    projected_dag = find_consistent_dag_extension(projected)
    assert isinstance(projected_dag, DAG)
    reversed_shortcut = DAG.from_graph(DirectedBidirectedGraph(
        nodes=projected_dag.topology.nodes,
        directed=(projected_dag.topology.directed - {("0", "2")}) | {("2", "0")},
    ))
    # Reverse only the shortcut. Both DAGs have the same skeleton and
    # unshielded colliders 3→0←4 and 3→2←4.
    assert dag_markov_equivalent(projected_dag, reversed_shortcut)
    assert CPDAG.from_dag(projected_dag).topology.edge("0", "2") == (Mark.TAIL, Mark.TAIL)
    nonamenable = CPDAG.from_dag(DAG.from_graph(DirectedBidirectedGraph(
        nodes=labels, directed=common,
    )))
    assert not _amenable_for_every_path(nonamenable, "0", "2")
    assert not load_amenable(nonamenable, treatment="0", outcome="2")


def test_all_four_vertex_dags_against_literal_amenability_and_oset() -> None:
    labels = ("A", "B", "C", "D")
    for edges in all_dags(labels):
        dag = DAG.from_graph(DirectedBidirectedGraph(nodes=labels, directed=edges))
        graph = CPDAG.from_dag(dag)
        for treatment, outcome in permutations(labels, 2):
            expected_amenable = _amenable_for_every_path(graph, treatment, outcome)
            assert load_amenable(graph, treatment=treatment, outcome=outcome) == expected_amenable
            if not expected_amenable or outcome not in graph.topology.possible_descendants_strict(treatment):
                continue
            causal = causal_nodes(labels, edges, {treatment}, {outcome})
            assert causal
            forbidden = {treatment} | {v for v in labels if any(
                descendant(labels, edges, node, v) for node in causal
            )}
            expected_parents = {a for a, b in edges if b in causal} - forbidden
            assert set(load_optimal_adjustment_set(graph, treatment=treatment, outcome=outcome)) == expected_parents
