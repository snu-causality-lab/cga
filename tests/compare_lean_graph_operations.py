"""Compare CGA graph operations with Open Causal Science replay exports."""

import argparse
import json
from pathlib import Path

from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    ChainGraph,
    DAG,
    DirectedBidirectedGraph,
    EndpointMarkedGraph,
    Mark,
    amp_p_separated,
    d_separated,
    find_ancestral_instrument,
    find_dag_independence_map_violation,
    find_minimal_lwf_separator,
    lwf_separated,
    lwf_separator_is_minimal,
    m_separated,
    sigma_separated,
)
from causal_graph_algorithms.separation import _edge_atoms, _m_separated_sets_unchecked


def compare_independence_maps(export):
    for case in export["cases"]:
        reference, candidate = (
            DAG.from_graph(DirectedBidirectedGraph(
                nodes=case[role]["vertices"], directed=case[role]["edges"],
            ))
            for role in ("g", "h")
        )
        witness = find_dag_independence_map_violation(reference, candidate)
        expected = case["expected"]
        if (witness is None) != expected["is_independence_map"]:
            raise SystemExit(f'{case["id"]}: independence-map verdict differs from Lean')
        if witness is not None:
            left, right, given = witness.left, witness.right, witness.conditioned_on
            replay = expected["witness"]
            if ({left, right} != {replay["source"], replay["target"]}
                    or set(given) != set(replay["conditioned"])
                    or not d_separated(candidate, left, right, given)
                    or d_separated(reference, left, right, given)):
                raise SystemExit(f'{case["id"]}: independence-map witness differs from Lean')
    return len(export["cases"])


def compare_ancestral_instruments(export):
    case = export["ancestral_instrument"]
    treatment, outcome, instrument = (case[role] for role in ("treatment", "outcome", "instrument"))
    graph = DAG.from_graph(DirectedBidirectedGraph(
        nodes=case["vertices"], directed=case["directed_edges"],
    ))
    result = find_ancestral_instrument(graph, treatment, outcome, instrument, measured=case["measured"])
    if result is None or set(result.conditioning) != set(case["expected_covariates"]):
        raise SystemExit("Figure 1(B): ancestral instrument differs from Lean")
    cut = DAG.from_graph(DirectedBidirectedGraph(
        nodes=graph.topology.nodes,
        directed=(edge for edge in graph.topology.directed if edge != (treatment, outcome)),
    ))
    given = result.conditioning
    checks = (
        (d_separated(cut, outcome, instrument, given), "expected_outcome_separated"),
        (not d_separated(cut, treatment, instrument, given), "expected_treatment_connected"),
        (d_separated(cut, outcome, instrument), "expected_outcome_separated_without_covariates"),
    )
    if any(actual != case[key] for actual, key in checks):
        raise SystemExit("Figure 1(B): d-separation differs from Lean")

    case = export["nearest_separator"]
    outcome, instrument = case["outcome"], case["instrument"]
    for start, end, key in (
        (outcome, instrument, "expected_outcome_side"),
        (instrument, outcome, "expected_instrument_side"),
    ):
        # The auxiliary arrow end → X ensures relevance. Cutting X → start
        # leaves the same nearest-separator query as in the original figure.
        graph = DAG.from_graph(DirectedBidirectedGraph(
            nodes=(*case["vertices"], "X"),
            directed=(*case["directed_edges"], (end, "X"), ("X", start)),
        ))
        result = find_ancestral_instrument(
            graph, "X", start, end, measured=(*case["measured"], "X"),
        )
        if result is None or set(result.conditioning) != set(case[key]):
            raise SystemExit(f"Figure 2: nearest separator from {start} differs from Lean")
    return 3


def compare_sigma_separation(export):
    graphs = {
        case["id"]: DirectedBidirectedGraph(
            nodes=case["vertices"], directed=case["directed"], bidirected=case["bidirected"],
        )
        for case in export["graphs"]
    }
    acyclic = {name: AcyclicDirectedBidirectedGraph.from_graph(graphs[name])
               for name in ("canonical", "alternative")}
    count = 0
    for query in export["queries"]:
        left, right, given = (query[role] for role in ("left", "right", "given"))
        for verdict in query["verdicts"]:
            name, criterion = verdict["graph"], verdict["criterion"]
            if criterion == "sigma":
                result = sigma_separated(graphs[name], left, right, given)
            elif criterion == "m" and name in acyclic:
                result = m_separated(acyclic[name], left, right, given)
            elif criterion == "m" and name == "cyclic":
                graph = graphs[name]
                result = _m_separated_sets_unchecked(
                    graph.nodes, _edge_atoms(graph), frozenset({left}), frozenset({right}), frozenset(given),
                )
            else:
                raise SystemExit(f"Unknown separation criterion {criterion} for {name}")
            if result != verdict["expected_separated"]:
                raise SystemExit(f"{name} {criterion}: {left}, {right} given {given} differs from Lean")
            count += 1
    return count


def compare_chain_graphs(export):
    graphs = {}
    for case in export["graphs"]:
        edges = [(a, Mark.TAIL, b, Mark.ARROW) for a, b in case["directed"]]
        edges.extend((a, Mark.TAIL, b, Mark.TAIL) for a, b in case["undirected"])
        topology = EndpointMarkedGraph(nodes=case["vertices"], edges=edges)
        graphs[case["id"]] = ChainGraph.from_graph(topology)
    count = 0
    for query in export["separation_queries"]:
        graph = graphs[query["graph"]]
        left, right, given = (query[role] for role in ("left", "right", "conditioned"))
        for name, separate in (("lwf", lwf_separated), ("amp", amp_p_separated)):
            if separate(graph, left, right, given) != query[f"expected_{name}_separated"]:
                raise SystemExit(f'{query["graph"]}: {name} separation differs from Lean for {query}')
            count += 1
    for query in export["separator_queries"]:
        graph = graphs[query["graph"]]
        left, right = query["left"], query["right"]
        result = find_minimal_lwf_separator(graph, left, right, allowed=query["allowed"])
        expected = {frozenset(vertices) for vertices in query["expected_minimal_separators"]}
        if ((result is None and expected) or (result is not None and frozenset(result) not in expected)
                or any(not lwf_separator_is_minimal(graph, left, right, vertices) for vertices in expected)):
            raise SystemExit(f'{query["graph"]}: minimal-separator verdict differs from Lean for {query}')
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="Directory containing the OCS JSON exports")
    parser.add_argument("--chain-graphs", action="store_true", help="Also check chain-graphs.json")
    args = parser.parse_args()
    comparisons = [
        ("nandy-independence-map.json", compare_independence_maps),
        ("ancestral-instrument.json", compare_ancestral_instruments),
        ("sigma-separation.json", compare_sigma_separation),
    ]
    if args.chain_graphs:
        comparisons.append(("chain-graphs.json", compare_chain_graphs))
    for filename, compare in comparisons:
        count = compare(json.loads((args.fixtures / filename).read_text()))
        print(f"{filename}: {count} CGA/Lean comparisons agree")


if __name__ == "__main__":
    main()
