"""Compare graph-based intervention designs with the OCS Lean fixtures."""

import argparse
from fractions import Fraction
import json
from math import prod
from pathlib import Path

from causal_graph_algorithms import (
    CPDAG,
    DAG,
    DirectedBidirectedGraph,
    EndpointMarkedGraph,
    Mark,
    PerfectInterventionState,
    bounded_chordal_intervention_targets,
    choose_singleton_intervention,
    count_interventional_dags,
    covered_edges,
    find_minimum_atomic_verifying_set,
    score_single_interventions,
    unseparated_skeleton_edges,
)


def check(actual, expected, name):
    if actual != expected:
        raise SystemExit(f"{name}: CGA {actual!r} differs from Lean {expected!r}")


def edges(rows):
    return tuple((str(a), str(b)) for a, b in rows)


def make_dag(vertices, arrows):
    return DAG.from_graph(DirectedBidirectedGraph(nodes=tuple(map(str, vertices)), directed=edges(arrows)))


def make_cpdag(vertices, lines, arrows=()):
    return CPDAG.from_graph(EndpointMarkedGraph(
        nodes=tuple(map(str, vertices)),
        edges=(
            *((a, Mark.TAIL, b, Mark.TAIL) for a, b in edges(lines)),
            *((a, Mark.TAIL, b, Mark.ARROW) for a, b in edges(arrows)),
        ),
    ))


def undirected(graph):
    return {frozenset((a, b)) for a, left, b, right in graph.topology.edges if left is right is Mark.TAIL}


def cut(arrows, target):
    return tuple((a, b) for a, b in arrows if (a in target) != (b in target))


def parents_by_outcome(state, target):
    return {
        frozenset(a for a, b in outcome.cut_orientations[0] if b == target): outcome
        for outcome in state.partition((target,))
    }


def compare_he_geng(fixture):
    count = 0
    for row in fixture["graphs"]:
        state = PerfectInterventionState.from_cpdag(make_cpdag(
            row["vertices"], row["undirected"], row["directed"],
        ))
        original_lines = undirected(state.essential_graph)
        computed = {score.vertex: score for score in score_single_interventions(state)}
        for target_row in row["targets"]:
            v = str(target_row["target"])
            masses = {
                frozenset(a for a in parents if frozenset((a, v)) in original_lines): outcome.dag_count
                for parents, outcome in parents_by_outcome(state, v).items()
            }
            expected = {
                frozenset(map(str, outcome["parents"])): outcome["mass_numerator"]
                for outcome in target_row["outcomes"]
            }
            name = (row["id"], v)
            check(masses, expected, name)
            check(computed[v].worst_remaining_dags, target_row["largest_block"], name)
            check(sum(masses.values()), target_row["mass_denominator"], name)
            check(prod(n**n for n in masses.values()), target_row["entropy_product"], name)
            count += 1
    return count


def root(dag):
    return next(v for v in dag.topology.nodes if not dag.topology.directed_parents(v))


def compare_opt_single(fixture):
    state = PerfectInterventionState.from_cpdag(make_cpdag(fixture["vertices"], fixture["edges"]))
    truth = str(fixture["true_root"])
    actual = next(dag for dag in state.iter_compatible_dags() if root(dag) == truth)
    expected = fixture["expected"]
    for i, target in enumerate(expected["selected_targets"]):
        check({root(dag) for dag in state.iter_compatible_dags()},
              set(map(str, expected["compatible_roots"][i])), ("OptSingle roots", i))
        check(undirected(state.essential_graph),
              {frozenset(pair) for pair in edges(expected["unresolved_edges"][i])}, ("OptSingle edges", i))
        chosen = choose_singleton_intervention(state, criterion="opt_single")
        check(chosen, str(target) if target is not None else None, ("OptSingle target", i))
        if chosen is not None:
            check([score.worst_unoriented_edges for score in score_single_interventions(state)],
                  expected["candidate_scores"][i], ("OptSingle scores", i))
            state = state.observe((chosen,), (cut(actual.topology.directed, {chosen}),))
    return len(expected["selected_targets"])


def compare_ghassami(fixture):
    state = PerfectInterventionState.from_cpdag(make_cpdag(fixture["vertices"], fixture["edges"]))
    before = len(undirected(state.essential_graph))
    by_root = {root(dag): dag for dag in state.iter_compatible_dags()}
    for row in fixture["expected"]:
        targets = tuple(map(str, row["targets"]))
        counts = [
            before - len(undirected(state.observe(
                targets, tuple(cut(by_root[str(r)].topology.directed, {v}) for v in targets),
            ).essential_graph))
            for r in fixture["truth_roots"]
        ]
        check(counts, row["per_root_counts"], ("Ghassami root gains", targets))
        check(state.expected_new_orientations(targets), Fraction(row["numerator"], fixture["denominator"]),
              ("Ghassami expected gain", targets))
    return len(fixture["expected"])


def compare_verification_and_count(fixture):
    row = fixture["choo_et_al_2022"]
    truth = make_dag(row["vertices"], row["directed_edges"])
    state = PerfectInterventionState.from_cpdag(CPDAG.from_dag(truth))
    check(set(covered_edges(truth)), set(edges(row["covered_edges"])), "covered edges")
    for case in row["verification"]:
        targets = tuple(map(str, case["targets"]))
        outcome = state.observe(targets, tuple(cut(truth.topology.directed, {v}) for v in targets))
        check(outcome.dag_count == 1, case["verifies"], ("verifying set", targets))
    costs = dict(zip(map(str, row["vertices"]), row["costs"], strict=True))
    for objective, weights in (
        ("cardinality", None), ("sum_of_costs", costs),
        ("alpha_one_beta_one", {v: cost + 1 for v, cost in costs.items()}),
    ):
        optimum = row[objective]
        result = find_minimum_atomic_verifying_set(truth, costs=weights)
        check(result.total_cost, optimum["value"], objective)
        check(set(result.targets) in [set(map(str, choice)) for choice in optimum["minimizers"]], True, objective)

    row = fixture["wienobst_et_al_2023"]
    state = PerfectInterventionState.from_cpdag(make_cpdag(row["vertices"], row["observational_undirected"]))
    target = str(row["target"])
    check(state.dag_count, row["observational_dag_count"], "observational count")
    outcomes = parents_by_outcome(state, target)
    for case in row["outcomes"]:
        outcome = outcomes[frozenset(map(str, case["parents"]))]
        representative = make_dag(row["vertices"], case["dags"][0])
        check(outcome.dag_count, case["dag_count"], "I-MEC block count")
        check(count_interventional_dags(representative, ((), target)), case["component_product"], "I-MEC product")
        check(undirected(outcome.essential_graph),
              {frozenset(pair) for pair in edges(case["remaining_undirected"])}, "I-MEC remaining edges")
    return len(fixture["choo_et_al_2022"]["verification"]) + 3 + len(row["outcomes"])


def compare_lindgren(fixture):
    graph = make_cpdag(range(fixture["vertex_count"]), fixture["edges"])
    cap = fixture["target_limit"]
    targets = bounded_chordal_intervention_targets(graph.topology, max_target_size=cap)
    check(len(targets), fixture["algorithm_2"]["count"], "Lindgren Algorithm 2 count")
    check(sorted(map(len, targets)), fixture["algorithm_2"]["color_class_sizes"], "Lindgren color sizes")
    check(unseparated_skeleton_edges(graph, targets=targets), (), "Lindgren Algorithm 2 coverage")
    witness = tuple(tuple(map(str, row)) for row in fixture["optimum"]["targets"])
    check(all(len(target) <= cap for target in witness), True, "Lindgren witness cap")
    check(unseparated_skeleton_edges(graph, targets=witness), (), "Lindgren witness coverage")
    bound = fixture["printed_theorem_11"]
    factor = Fraction(bound["factor_numerator"], bound["factor_denominator"])
    check(len(targets) <= factor * len(witness), bound["bound_holds"], "Lindgren printed bound")
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="OCS replay/fixtures directory")
    directory = parser.parse_args().fixtures
    comparisons = (
        ("he-geng-singleton.json", compare_he_geng),
        ("opt-single-figure3.json", compare_opt_single),
        ("budgeted-singleton-coverage.json", compare_ghassami),
        ("active-verification-and-component-product.json", compare_verification_and_count),
        ("lindgren-sparse-design.json", compare_lindgren),
    )
    for name, compare in comparisons:
        count = compare(json.loads((directory / name).read_text(encoding="utf-8")))
        print(f"{name}: {count} CGA/Lean case comparisons agree")


if __name__ == "__main__":
    main()
