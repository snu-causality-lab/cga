import pytest

from causal_graph_algorithms import (
    ChainGraph,
    DAG,
    EndpointMarkedGraph,
    GraphValidationError,
    SeparationDomainError,
    d_separated,
    lwf_minimal_complexes,
    lwf_separated,
    lwf_separated_sets,
)


def _chain(text):
    return ChainGraph.from_graph(EndpointMarkedGraph.from_text(text))


@pytest.mark.parametrize("text", [
    "A --- B; A --> C; C --> B",
    "A --- B; B --- C; A --> C",
    "A --> B; B --> C; C --> A",
    "A <-> B",
    "A o-> B",
])
def test_chain_graph_rejects_incompatible_edges_or_component_cycles(text):
    with pytest.raises(GraphValidationError):
        _chain(text)


def test_lwf_flag_and_conditioned_line_interior():
    flag = _chain("A --> B; B --- C")
    assert not lwf_separated(flag, "A", "C")
    assert lwf_separated(flag, "A", "C", ("B",))

    outside_parent = _chain("A --- B; B --- C; D --> B")
    assert lwf_separated(outside_parent, "A", "C", ("B",))
    assert lwf_separated(outside_parent, "A", "C", ("B", "D"))


def test_lwf_marries_parents_of_different_members_of_a_retained_component():
    graph = _chain("A --> B; B --- C; D --> C")
    assert lwf_separated(graph, "A", "D")
    assert not lwf_separated(graph, "A", "D", ("B",))
    assert not lwf_separated(graph, "A", "D", ("B", "C"))
    assert not lwf_separated_sets(graph, ("A", "B"), ("D",), ("C",))


def test_lwf_set_queries_use_the_common_separation_domain():
    graph = _chain("A --> B; B --- C")
    with pytest.raises(SeparationDomainError):
        lwf_separated_sets(graph, (), ("C",))
    with pytest.raises(SeparationDomainError):
        lwf_separated_sets(graph, ("A",), ("C",), ("A",))


def test_lwf_agrees_with_d_separation_on_a_dag():
    text = "A --> B; C --> B; B --> D"
    chain_graph = _chain(text)
    dag = DAG.from_text(text)
    for given in ((), ("B",), ("D",), ("B", "D")):
        assert lwf_separated(chain_graph, "A", "C", given) == d_separated(dag, "A", "C", given)


def test_lwf_minimal_complexes_exclude_chords_and_do_not_repeat_reversals():
    chain = _chain("A; B; C; D; A --> B; B --- C; D --> C")
    assert lwf_minimal_complexes(chain) == (("A", "B", "C", "D"),)

    with_chord = _chain("A; B; C; D; A --> B; A --> C; B --- C; D --> C")
    assert lwf_minimal_complexes(with_chord) == (("A", "C", "D"),)

    shielded = _chain("A --> B; C --> B; A --> C")
    assert lwf_minimal_complexes(shielded) == ()

    two_paths = _chain("A --> B; B --- C; B --- D; C --- E; D --- E; Z --> E")
    assert lwf_minimal_complexes(two_paths) == (("A", "B", "C", "E", "Z"), ("A", "B", "D", "E", "Z"))
