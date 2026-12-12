"""Induced graphs and graphical non-redundancy for mixed policy scopes."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TypeAlias

from ._validation import node_positions, normalize_seeds, require_vertex
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG, DirectedBidirectedGraph
from .errors import GraphValidationError
from .separation import m_separated
from .subgraph import induced_subgraph


_PolicyScope: TypeAlias = Mapping[str, str | Iterable[str]]


def _normalize_scope(
    graph: AcyclicDirectedBidirectedGraph | DAG, scope: _PolicyScope,
) -> dict[str, frozenset[str]]:
    if not isinstance(graph, (AcyclicDirectedBidirectedGraph, DAG)):
        raise GraphValidationError("mixed policies require a validated DAG or ADMG")
    if not isinstance(scope, Mapping):
        raise GraphValidationError("a mixed policy scope must map actions to contexts")
    positions = node_positions(graph.topology.nodes)
    normalized = {
        require_vertex(positions, action): normalize_seeds(positions, contexts)
        for action, contexts in scope.items()
    }
    if any(action in contexts for action, contexts in normalized.items()):
        raise GraphValidationError("a policy action cannot be its own context")
    return normalized


def _induced_policy_graph(
    topology: DirectedBidirectedGraph, scope: Mapping[str, frozenset[str]],
) -> AcyclicDirectedBidirectedGraph:
    directed = {(left, right) for left, right in topology.directed if right not in scope}
    directed.update((context, action) for action, contexts in scope.items() for context in contexts)
    return AcyclicDirectedBidirectedGraph.from_graph(DirectedBidirectedGraph(
        nodes=topology.nodes,
        directed=directed,
        bidirected=((left, right) for left, right in topology.bidirected if left not in scope and right not in scope),
    ))


def policy_induced_graph(
    graph: AcyclicDirectedBidirectedGraph | DAG, scope: _PolicyScope,
) -> AcyclicDirectedBidirectedGraph:
    """Construct the acyclic policy graph of Lee and Bareinboim (2020), Definition 1.

    The scope maps actions to allowed contexts. Policy mechanisms sever the
    original incoming directed and bidirected edges of actions and introduce
    context-to-action arrows. The resulting graph must be acyclic.
    """
    normalized = _normalize_scope(graph, scope)
    return _induced_policy_graph(graph.topology, normalized)


@dataclass(frozen=True, slots=True)
class MixedPolicyRedundancy:
    """Failures of the ancestor and context separation conditions."""

    redundant_actions: tuple[str, ...]
    redundant_contexts: tuple[tuple[str, str], ...]

    @property
    def is_nonredundant(self) -> bool:
        return not self.redundant_actions and not self.redundant_contexts


def mixed_policy_redundancy(
    graph: AcyclicDirectedBidirectedGraph | DAG, *, reward: str, scope: _PolicyScope,
) -> MixedPolicyRedundancy:
    """Test the graphical conditions in Lee and Bareinboim (2020), Theorem 1.

    Context witnesses are ordered ``(action, context)``. The amended
    sufficiency result permits sufficiently large finite domains, unused
    structural inputs, and independent policy randomness. The function
    evaluates the graphical conditions of ordinary non-redundancy.
    """
    normalized = _normalize_scope(graph, scope)
    nodes = graph.topology.nodes
    require_vertex(node_positions(nodes), reward)
    if reward in normalized or any(reward in contexts for contexts in normalized.values()):
        raise GraphValidationError("the reward is excluded from policy actions and contexts")
    induced = _induced_policy_graph(graph.topology, normalized)
    ancestors = induced.topology.directed_ancestors_strict(reward)
    actions = tuple(node for node in nodes if node in normalized)
    redundant_contexts = []
    for action in actions:
        contexts = normalized[action]
        if not contexts:
            continue
        remainder = induced_subgraph(induced, (node for node in nodes if node != action))
        for context in nodes:
            if context in contexts and m_separated(remainder, context, reward, contexts - {context}):
                redundant_contexts.append((action, context))
    return MixedPolicyRedundancy(
        tuple(action for action in actions if action not in ancestors),
        tuple(redundant_contexts),
    )
