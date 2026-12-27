"""Worst-case nonadaptive singleton design from LazyIter (ICML 2020), §5.2."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations

from .adaptive_intervention import undirected_chain_components
from .endpoint_marked import EndpointMarkedGraph, Mark
from .errors import GraphValidationError
from .experimental_design import _intervention_weights
from .intervention_cut_configurations import enumerate_intervention_cut_configurations
from .pdag import CPDAG, PDAG
from .separator_search import SearchBudgetExceeded


@dataclass(frozen=True, slots=True)
class BudgetedSingletonDesign:
    """Separate experiments and the minimum directions learned over all outcomes."""

    targets: tuple[tuple[str], ...]
    total_cost: Fraction
    guaranteed_orientations: int


def find_budgeted_singleton_design(
    graph: CPDAG,
    budget: int | Fraction,
    *,
    costs: Mapping[str, int | Fraction] | None = None,
    max_states: int = 100_000,
) -> BudgetedSingletonDesign:
    """Maximize the worst-case number of directed edges under the given budget.

    The input is a nonempty connected undirected chordal CPDAG. Each returned
    singleton is a separate perfect intervention. Costs are nonnegative and
    default to one. Ties favor lower cost, then fewer experiments, then the
    input's vertex order.

    The recurrence is Eq. (4) of AhmadiTeshnizi et al. (2020). Singleton
    outcomes come from exact cut configurations and Meek closure. The work
    limit counts subsets considered, new nontrivial score states, and attempted
    cut assignments for each new component and intervention target.
    """
    if not isinstance(graph, CPDAG):
        raise GraphValidationError("budgeted singleton design requires a CPDAG")
    topology = graph.topology
    if any(left is not Mark.TAIL or right is not Mark.TAIL for _, left, _, right in topology.edges):
        raise GraphValidationError("the CPDAG must be undirected")
    if len(topology.nodes) != 1 and undirected_chain_components(graph) != (topology,):
        raise GraphValidationError("the CPDAG must be nonempty and connected")
    if isinstance(budget, bool) or not isinstance(budget, (int, Fraction)) or budget < 0:
        raise GraphValidationError("budget must be a nonnegative integer or Fraction")
    if costs is not None and not isinstance(costs, Mapping):
        raise GraphValidationError("costs must be a mapping from vertices to intervention costs")
    if type(max_states) is not int or max_states < 1:
        raise GraphValidationError("max_states must be a positive integer")

    weights = _intervention_weights(topology.nodes, costs)
    if not topology.edges:
        return BudgetedSingletonDesign((), Fraction(), 0)
    remaining = max_states

    def charge(amount: int = 1) -> None:
        nonlocal remaining
        remaining -= amount
        if remaining < 0:
            raise SearchBudgetExceeded(f"budgeted singleton design exceeds max_states={max_states}")

    @cache
    def outcomes(
        component: EndpointMarkedGraph, vertex: str,
    ) -> tuple[tuple[int, tuple[EndpointMarkedGraph, ...]], ...]:
        # A singleton cuts every line incident to its target in this component.
        cut_configurations = 1 << len(component.undirected_neighbors(vertex))
        charge(cut_configurations)
        cuts = enumerate_intervention_cut_configurations(
            CPDAG.from_graph(component), targets=vertex, max_configurations=cut_configurations,
        )
        rows = []
        for cut in cuts:
            residual = undirected_chain_components(PDAG.from_graph(cut.essential_graph.topology))
            directed = len(component.edges) - sum(len(subgraph.edges) for subgraph in residual)
            rows.append((directed, residual))
        return tuple(rows)

    @cache
    def score(component: EndpointMarkedGraph, targets: frozenset[str]) -> int:
        if not targets:
            return 0
        charge()
        vertex = next(node for node in component.nodes if node in targets)
        return min(
            directed + sum(score(part, targets.intersection(part.nodes)) for part in residual)
            for directed, residual in outcomes(component, vertex)
        )

    eligible = tuple(vertex for vertex in topology.nodes if weights[vertex] <= budget)
    best = BudgetedSingletonDesign((), Fraction(), 0)
    for count in range(1, len(eligible) + 1):
        for targets in combinations(eligible, count):
            charge()
            cost = sum((weights[vertex] for vertex in targets), Fraction())
            if cost > budget:
                continue
            value = score(topology, frozenset(targets))
            if (-value, cost, count) < (-best.guaranteed_orientations, best.total_cost, len(best.targets)):
                best = BudgetedSingletonDesign(tuple((vertex,) for vertex in targets), cost, value)
    return best
