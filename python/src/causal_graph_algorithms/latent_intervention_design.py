"""Graph-based intervention designs for causal discovery with latent roots."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain, combinations, islice
from math import comb

from ._validation import node_positions, normalize_nodes, normalize_seeds, require_vertex
from .directed_bidirected import DAG
from .errors import GraphValidationError
from .experimental_design import _intervention_weights
from .separator_search import SearchBudgetExceeded


@dataclass(frozen=True, slots=True)
class AdjacentLatentTestBatch:
    """An induced matching and the two target sets used in its do-see tests."""

    edges: tuple[tuple[str, str], ...]
    see_targets: tuple[str, ...]
    do_targets: tuple[str, ...]


def plan_adjacent_latent_tests(graph: DAG) -> tuple[AdjacentLatentTestBatch, ...]:
    """Plan the two experiments per color in Kocaoglu et al. (2017), Algorithm 5.

    Supply the directed subgraph on the observed variables. The groups are
    obtained by greedy strong edge coloring of its skeleton. For each group,
    the see targets contain the parents outside the matching endpoints. The
    do targets additionally contain the tails in the matching. Graph and
    statistical assumptions for interpreting the do-see tests belong to
    Theorem 6. This function constructs the target sets.
    """
    if not isinstance(graph, DAG):
        raise GraphValidationError("adjacent latent tests require the observed DAG")
    raw = graph.topology
    positions = node_positions(raw.nodes)
    neighbors = {
        v: raw.directed_parents(v) | raw.directed_children(v) for v in raw.nodes
    }
    groups: list[list[tuple[str, str]]] = []
    endpoints: list[set[str]] = []
    for left, right in sorted(raw.directed, key=lambda edge: (positions[edge[0]], positions[edge[1]])):
        forbidden = neighbors[left] | neighbors[right] | {left, right}
        for group, members in zip(groups, endpoints, strict=True):
            if not forbidden.intersection(members):
                group.append((left, right))
                members.update((left, right))
                break
        else:
            groups.append([(left, right)])
            endpoints.append({left, right})

    batches: list[AdjacentLatentTestBatch] = []
    for group, members in zip(groups, endpoints, strict=True):
        parents = {parent for v in members for parent in raw.directed_parents(v)} - members
        interventions = parents | {left for left, _ in group}
        batches.append(AdjacentLatentTestBatch(
            tuple(group),
            tuple(v for v in raw.nodes if v in parents),
            tuple(v for v in raw.nodes if v in interventions),
        ))
    return tuple(batches)


@dataclass(frozen=True, slots=True)
class StronglySeparatingDesign:
    """Experiments satisfying the ordered-pair condition and their total cost."""

    targets: tuple[tuple[str, ...], ...]
    total_cost: Fraction


def find_strongly_separating_design(
    nodes: Iterable[str],
    *,
    max_experiments: int,
    costs: Mapping[str, int | Fraction] | None = None,
) -> StronglySeparatingDesign | None:
    """Select a low-cost strongly separating design within an experiment budget.

    Compare the feasible SSMATRIX constructions of Addanki et al. (2020),
    Algorithm 1, with a constant-weight antichain. When one experiment per
    vertex is possible, singleton experiments attain minimum total cost.
    Return `None` if the budget is too small to support an antichain. Costs
    are additive over all targeted vertices and default to one per vertex.
    """
    if (isinstance(max_experiments, bool) or not isinstance(max_experiments, int)
            or max_experiments < 0):
        raise GraphValidationError("max_experiments must be a nonnegative integer")
    labels = normalize_nodes(nodes)
    weights = _intervention_weights(labels, costs)
    n = len(labels)
    if n < 2:
        return StronglySeparatingDesign((), Fraction())
    m = max_experiments
    if m >= n:
        return StronglySeparatingDesign(tuple((v,) for v in labels), sum(weights.values(), Fraction()))
    if comb(m, m // 2) < n:
        return None

    ordered = sorted(labels, key=weights.__getitem__, reverse=True)
    baseline_weight = next(r for r in range(1, m // 2 + 1) if comb(m, r) >= n)
    best_rows = tuple(islice(combinations(range(m), baseline_weight), n))
    best_cost = baseline_weight * sum(weights.values(), Fraction())
    reserved = (n - 1).bit_length()
    marker_start = m - reserved
    for singles in range(2 * m // 3 + 1):
        width = marker_start - singles
        if width <= 0:
            continue
        # Use a separate column for each code weight. This prevents codes of
        # different weights from becoming comparable by inclusion.
        suffixes = chain.from_iterable(
            combinations(range(singles, marker_start), rank)
            for rank in range(1, min(width, reserved) + 1)
        )
        rows = tuple((i,) for i in range(singles)) + tuple(
            (*bits, marker_start + len(bits) - 1)
            for bits in islice(suffixes, n - singles)
        )
        if len(rows) != n:
            continue
        cost = sum((weights[v] * len(row) for v, row in zip(ordered, rows, strict=True)), Fraction())
        if cost < best_cost:
            best_rows, best_cost = rows, cost

    membership = dict(zip(ordered, best_rows, strict=True))
    targets: list[list[str]] = [[] for _ in range(m)]
    for v in labels:
        for i in membership[v]:
            targets[i].append(v)
    return StronglySeparatingDesign(tuple(tuple(target) for target in targets if target), best_cost)


def p_colliders(
    graph: DAG, left: str, right: str, *, observed: str | Iterable[str], max_states: int = 100_000,
) -> tuple[str, ...]:
    """Find observed p-colliders in an explicit semi-Markovian DAG.

    Addanki et al. (2020), Definition 4.2, requires a collider on a simple
    path between two observed vertices and ancestry of an observed parent
    of either endpoint, allowing the parent itself. Unobserved variables
    must be exogenous roots with exactly two observed children. The search
    counts each visited simple-path prefix against `max_states` and raises
    `SearchBudgetExceeded` on exhaustion.
    """
    if not isinstance(graph, DAG):
        raise GraphValidationError("p-colliders require a DAG")
    if isinstance(max_states, bool) or not isinstance(max_states, int) or max_states < 1:
        raise GraphValidationError("max_states must be a positive integer")
    raw = graph.topology
    positions = node_positions(raw.nodes)
    left = require_vertex(positions, left)
    right = require_vertex(positions, right)
    observed_set = normalize_seeds(positions, observed)
    if left == right or {left, right} - observed_set:
        raise GraphValidationError("p-collider endpoints must be distinct and observed")
    for latent in positions.keys() - observed_set:
        children = raw.directed_children(latent)
        if raw.directed_parents(latent) or len(children) != 2 or children - observed_set:
            raise GraphValidationError("latent vertices must be exogenous roots with two observed children")

    endpoint_parents = (raw.directed_parents(left) | raw.directed_parents(right)) & observed_set
    eligible = raw.directed_ancestors_reflexive(endpoint_parents) & (observed_set - {left, right})
    if not eligible:
        return ()
    directed = set(raw.directed)
    neighbors = {
        v: tuple(sorted(raw.directed_parents(v) | raw.directed_children(v), key=positions.__getitem__))
        for v in raw.nodes
    }
    found: set[str] = set()
    stack: list[tuple[str, ...]] = [(left,)]
    states = 0
    while stack and found != eligible:
        states += 1
        if states > max_states:
            raise SearchBudgetExceeded("p-collider search exhausted max_states")
        path = stack.pop()
        if path[-1] == right:
            found.update(
                v for u, v, w in zip(path, path[1:], path[2:])
                if v in eligible and (u, v) in directed and (w, v) in directed
            )
        else:
            stack.extend((*path, v) for v in reversed(neighbors[path[-1]]) if v not in path)
    return tuple(v for v in raw.nodes if v in found)
