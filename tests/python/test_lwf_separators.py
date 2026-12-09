from itertools import combinations

import pytest

from causal_graph_algorithms import (
    ChainGraph,
    DAG,
    EndpointMarkedGraph,
    SeparatorDomainError,
    d_separated,
    find_minimal_lwf_separator,
    lwf_separator_is_minimal,
)


def _chain_graph(text):
    return ChainGraph.from_graph(EndpointMarkedGraph.from_text(text))


def test_lwf_finder_ignores_allowed_vertices_outside_endpoint_closure():
    graph = _chain_graph("A --> B; B --- C; D --> C")
    assert find_minimal_lwf_separator(graph, "A", "D", allowed="B") == ()
    assert lwf_separator_is_minimal(graph, "A", "D")
    assert not lwf_separator_is_minimal(graph, "A", "D", "B")


def test_lwf_minimal_separators_can_have_different_sizes():
    graph = _chain_graph("A --> B; B --- C; B --- E; C --> D; E --> D")
    result = find_minimal_lwf_separator(graph, "A", "D", allowed=("B", "C", "E"))
    assert result in (("B",), ("C", "E"))
    assert find_minimal_lwf_separator(graph, "A", "D", allowed=("E", "C")) == ("C", "E")
    assert find_minimal_lwf_separator(graph, "A", "D", allowed="C") is None
    assert lwf_separator_is_minimal(graph, "A", "D", "B")
    assert lwf_separator_is_minimal(graph, "A", "D", ("C", "E"))
    assert not lwf_separator_is_minimal(graph, "A", "D", ("B", "C", "E"))
    assert not lwf_separator_is_minimal(graph, "A", "D")


def test_lwf_separator_rejects_a_superfluous_isolated_vertex():
    dag = DAG.from_text("A -> B -> D; I")
    graph = _chain_graph("A --> B; B --> D; I")
    assert d_separated(dag, "A", "D", ("B", "I"))
    assert not lwf_separator_is_minimal(graph, "A", "D", ("B", "I"))


@pytest.mark.parametrize("text", [
    "A -> B -> D; A -> C -> D",
    "A -> B <- D; B -> C",
    "A -> D; A -> B; D -> C",
])
def test_lwf_separator_matches_literal_dag_subset_search(text):
    dag = DAG.from_text(text)
    graph = _chain_graph(text.replace(" -> ", " --> ").replace(" <- ", " <-- "))
    subsets = [frozenset(s) for size in range(3) for s in combinations(("B", "C"), size)]
    valid = {s for s in subsets if d_separated(dag, "A", "D", s)}
    minimal = {s for s in valid if not any(other < s for other in valid)}
    for given in subsets:
        assert lwf_separator_is_minimal(graph, "A", "D", given) == (given in minimal)
    for allowed in subsets:
        result = find_minimal_lwf_separator(graph, "A", "D", allowed=allowed)
        if any(s <= allowed for s in minimal):
            assert result is not None
            assert frozenset(result) in minimal and frozenset(result) <= allowed
        else:
            assert result is None


def test_lwf_separator_validates_vertex_roles():
    topology = EndpointMarkedGraph.from_text("A --> B; B --- C")
    graph = ChainGraph.from_graph(topology)
    with pytest.raises(SeparatorDomainError, match="ChainGraph"):
        find_minimal_lwf_separator(topology, "A", "C")
    with pytest.raises(SeparatorDomainError, match="distinct"):
        find_minimal_lwf_separator(graph, "A", "A")
    with pytest.raises(SeparatorDomainError, match="exclude"):
        find_minimal_lwf_separator(graph, "A", "C", allowed="A")
    with pytest.raises(SeparatorDomainError, match="unknown vertex"):
        lwf_separator_is_minimal(graph, "A", "C", "D")
