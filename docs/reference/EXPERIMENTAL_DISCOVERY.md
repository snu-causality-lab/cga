# Discovery from graph and experiment oracles

[Install CGA](../../README.md#install) and use the [quickstart](../QUICKSTART.md) to construct graphs. Choose by the inputs you have.

- Start with [skeleton and constraint checks](#learn-a-skeleton-or-check-its-constraints) for labels and a CI oracle, a collider-marked skeleton, a DAG or MAG with a vertex to check for removal, or a `ClosedPAG` with directed path constraints.
- Use [regime and graph comparisons](#use-interventions-and-compare-graph-representations) for candidate DAGs and regime CI decisions, a cyclic directed graph, an augmented MAG with soft targets, or context-specific DAGs.
- Use [design and direct effects](#design-experiments-and-recover-direct-effects) for an observational CPDAG with cut feedback, pairwise path responses, or exact experimental effects.
- Use [prediction and acquisition](#predict-and-choose-under-a-supplied-causal-model) for a graph with mutable mechanisms or a policy scope, a finite posterior and likelihoods, or binary mechanism tables.

CI oracles accept a `CIStatement` and return `True` for independence. A path oracle receives two different vertices and returns whether it detected a directed relation. A cut oracle receives a tuple of jointly manipulated vertices and returns ordered `(source, target)` arrows for every edge with exactly one endpoint in that tuple.

A search that raises `SearchBudgetExceeded` stopped at its work limit. `max_queries` bounds CI work for the skeleton and removability searches. `possible_dsep_candidates` uses `max_states` for explored paths, and `refine_skeleton_with_possible_dsep` uses `max_path_states` across all endpoints. `constrain_mag_ancestry` returns `None` after a completed search with zero compatible members. It raises `MAGListingResourceLimitError` when the full MAG class exceeds `max_members`.

## Learn a skeleton or check its constraints

| Published result | CGA operation and example |
| --- | --- |
| Sondhi–Shojaie, JMLR 2019, [Algorithm 1](https://www.jmlr.org/papers/volume20/17-601/17-601.pdf#page=8) | `reduced_pc_oracle_skeleton` returns the retained undirected edges and first separating set per deletion. It tests all conditioning sets up to `max_conditioning_size`, including those outside the current adjacency lists. The regression finds the non-neighbor separator `B`. [Global-separator regression](../../tests/python/test_oracle_skeleton_search.py) |
| Huang et al., JMLR 2020, Algorithm 1 and Theorem 1. [Paper](https://www.jmlr.org/papers/volume21/19-232/19-232.pdf#page=10) | `cdnod_oracle_skeleton` takes system labels, a separate context variable label and a CI oracle. Theorem 1 uses the model in §3.1, including context-dependent pseudo-confounders, faithfulness to the augmented graph, and absence of selection bias. Complete detection of changed modules assumes their context dependence stays detectable under the tested conditioning sets. [Context-separator regression](../../tests/python/test_oracle_skeleton_search.py) |
| Colombo–Maathuis–Kalisch–Richardson, Annals of Statistics 2012, Definition 3.3 and FCI Step 3. [Paper](https://doi.org/10.1214/11-AOS940) | `possible_dsep_candidates` follows simple paths whose interior triples are colliders or triangles. `refine_skeleton_with_possible_dsep` uses these fixed sets from the supplied collider-marked input to test each edge from both sides. The test removes a line using a separator outside its endpoint's neighbors. [Regression](../../tests/python/test_oracle_skeleton_search.py) |
| Borboudakis–Tsamardinos, ICML 2012, [§2](https://icml.cc/2012/papers/875.pdf#page=2) · [§3](https://icml.cc/2012/papers/875.pdf#page=3) | `constrain_mag_ancestry` takes a `ClosedPAG` and `required_paths` and `forbidden_paths` of ordered pairs. It returns the count and consensus marks of compatible directed mixed MAGs without selection edges, or `None` when none qualify. From `ClosedPAG.from_mag(MaximalAncestralGraph.from_text("X -> M; M -> Y"))`, requiring `X` to reach `Y` fixes both arrows. [Regression](../../tests/python/test_ancestral_structure_checks.py) |
| Mokhtarian et al., NeurIPS 2021, L-MARVEL Definition 4. [Paper](https://proceedings.neurips.cc/paper/2021/file/53edebc543333dfbf7c5933af792c9c4-Paper.pdf#page=5) | `find_removability_violation` checks a supplied DAG or MAG and returns a CI witness changed by vertex deletion. The middle of `A → M → B` fails while `M` in `A ↔ M ↔ B` is removable. [Regression](../../tests/python/test_ancestral_structure_checks.py) |
| Shiragur–Zhang–Uhler, ICML 2024, Algorithms 1–2. [Paper](https://proceedings.mlr.press/v235/shiragur24a.html) | `learn_causal_partition_graph` takes labels and CI decisions from a faithful, causally sufficient DAG. It returns the observational causal consistent partition graph and its vertex buckets. An unresolved chain and a collider with a child exercise the partition. [Partition regression](../../tests/python/test_intervention_structure_algorithms.py) |

```python
from causal_graph_algorithms import DAG, cdnod_oracle_skeleton, d_separated_sets

dag = DAG.from_text("C -> X; C -> Y; X -> Z")
result = cdnod_oracle_skeleton(
    ("X", "Y", "Z"), "C",
    lambda query: d_separated_sets(dag, query.left, query.right, query.given),
)
assert result.changing == ("X", "Y")
assert result.separating_sets[frozenset(("X", "Y"))] == ("C",)
```

For Possible-D-SEP, use a partial graph with circle and arrow marks as provided by the FCI collider stage. Each candidate must be reachable on a simple path with collider-or-triangle triples. If selection is present, the CI oracle in `refine_skeleton_with_possible_dsep` must account for the fixed selection variables.

```python
from causal_graph_algorithms import EndpointMarkedGraph, possible_dsep_candidates

graph = EndpointMarkedGraph.from_text("A o-> B; B <-> C; C o-o D")
assert set(possible_dsep_candidates(graph, "A", max_states=16)) == {"B", "C"}
```

## Use interventions and compare graph representations

| Published result | CGA operation and example |
| --- | --- |
| Wang–Solus–Yang–Uhler, NeurIPS 2017, Definitions 4.2–4.3. [Paper](https://proceedings.neurips.cc/paper/2017/file/275d7fb2fd45098ad5c3ece2ed4a2824-Paper.pdf#page=5) | `known_target_igsp_edges` reports I-covered and I-contradicting arrows from observational and regime minimal I-MAPs for the same permutation. Its callback receives a zero-based regime index and two vertices and reports marginal independence. The regression distinguishes intervention on the source from intervention on the destination. [Regression](../../tests/python/test_intervention_structure_algorithms.py) |
| Zhou–Kocaoglu, ICML 2026, Lemma 5.5 and Theorem 5.7. [Paper](https://proceedings.mlr.press/v306/zhou26s.html) | `realize_soft_intervention_mag` searches for a system ADMG and its transit pairs for an augmented MAG with known soft targets. Supply one named comparison vertex per pair of regimes. For regimes `(r0, r1, r2)`, the comparison vertices must be ordered as `(r0, r1)`, `(r0, r2)`, `(r1, r2)`. It returns a witness or `None` after completing the search without one. Exceeding `max_states` raises `SearchBudgetExceeded`. [Regression](../../tests/python/test_intervention_structure_algorithms.py) |
| Claassen–Mooij, UAI 2023, Algorithm 1. [Paper](https://proceedings.mlr.press/v216/claassen23a/claassen23a.pdf#page=7) | `cyclic_markov_graph` constructs a `CyclicMarkovGraph` from a `DAG` or a directed-only `DirectedBidirectedGraph`. The result exposes `.topology` and the marked triples in `.virtual_v_structures`. [Cyclic equivalence queries](CLAASSEN_DISCOVERY.md#cyclic-equivalence) · [Regression](../../tests/python/test_intervention_structure_algorithms.py) |
| Duarte–Solus, JRSS B 2026, Definitions 8–9 and Theorem 10. [Paper](https://academic.oup.com/jrsssb/article/88/2/567/8273644) | `interventional_context_dags_equivalent` compares supplied minimal context DAGs and their regime targets. The caller supplies the context structure and the CS-completeness premise. The regression requires a common regime bijection across contexts. [Regression](../../tests/python/test_intervention_structure_algorithms.py) |
| Hyttinen–Eberhardt–Järvisalo, UAI 2014, [Equation (1)](https://www.its.caltech.edu/~fehardt/papers/HEJ_UAI2014.pdf#page=2) · [Supplement F](https://www.its.caltech.edu/~fehardt/papers/HEJ_UAI2014.pdf#page=13) | `minimum_weight_ci_violations` returns the minimum weighted penalty, all tied candidate indices, and their violated constraints over supplied DAGs or ADMGs. Each judgment can have its own hard targets and can refer to a measured subset. [Regression](../../tests/python/test_piecemeal_intervention_learning.py) |
| Matiasz et al., IEEE Access 2021, §III and Algorithm 1. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8442252/) | `classify_piecemeal_experiment` takes supplied DAG candidates and a two-variable experiment. It reports the graph features and dependence answers that remain possible under baseline observation or single-endpoint intervention. [Regression](../../tests/python/test_piecemeal_intervention_learning.py) |

```python
from causal_graph_algorithms import DirectedBidirectedGraph, Mark, cyclic_markov_graph

graph = DirectedBidirectedGraph(
    nodes=("P", "A", "B", "Q"),
    directed=(("P", "A"), ("A", "B"), ("B", "A"), ("Q", "B")),
)
cmag = cyclic_markov_graph(graph)
assert cmag.topology.edge("A", "B") == (Mark.TAIL, Mark.TAIL)
assert cmag.virtual_v_structures == (("P", "A", "Q"), ("P", "B", "Q"))
```

## Design experiments and recover direct effects

| Published result | CGA operation and example |
| --- | --- |
| Hu–Li–Vetta, NeurIPS 2014, Theorem 3.2. [Paper](https://proceedings.neurips.cc/paper_files/paper/2014/file/8d2b9ed03b9f254b0f11c388573b7466-Paper.pdf#page=6) | `randomized_cut_intervention_design` starts with a finite perfect-intervention state and a cut oracle. It tries one Bernoulli cut, then colors the unresolved chordal components in parallel. A seeded clique on four vertices resolves in two experiments. [Regression](../../tests/python/test_randomized_interventional_path_queries.py) |
| Bello–Honorio, NeurIPS 2018, Algorithm 1. [Paper](https://proceedings.neurips.cc/paper/2018/file/a0b45d1bb84fe1bedbb8449764c4d5d5-Paper.pdf#page=5) | `learn_interventional_transitive_reduction` recovers the transitive reduction of a DAG. A Boolean `True` asserts directed reachability. The oracle can miss transitively implied pairs and must detect the essential direct pairs without spurious positives. A diamond's transitive shortcut is removed. [Regression](../../tests/python/test_randomized_interventional_path_queries.py) |
| Hyttinen–Eberhardt–Hoyer, JMLR 2012, §4.1. [Paper](https://jmlr.org/papers/volume13/hyttinen12a/hyttinen12a.pdf#page=19) | `solve_llc_direct_effects` takes exact target-to-passive effects from canonical experiments in a weakly stable linear equilibrium model. It reports the coefficients fixed by the equations and lists the undetermined coordinates in `unresolved`. Equation (16) sums over other passive observations. [Regression](../../tests/python/test_llc_direct_effects.py) |

In the random-cut design, build the state from an observational `CPDAG`. `max_dags` bounds the initial class enumeration. `targets` records the executed experiments, and `state.dag_count == 1` means the supplied feedback determined a unique DAG.

```python
from random import Random
from causal_graph_algorithms import (
    CPDAG, DAG, EndpointMarkedGraph, PerfectInterventionState,
    randomized_cut_intervention_design,
)

graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; A --- C; B --- C"))
state = PerfectInterventionState.from_cpdag(graph, max_dags=16)
truth = DAG.from_text("A -> B; A -> C; B -> C")

def observe_cut(targets):
    return tuple((a, b) for a, b in truth.topology.directed if (a in targets) != (b in targets))

design = randomized_cut_intervention_design(state, observe_cut, rng=Random(2))
assert design.targets
assert design.state.dag_count == 1
```

```python
from fractions import Fraction
from causal_graph_algorithms import LLCExperiment, solve_llc_direct_effects

experiments = (
    LLCExperiment(("A",), {("A", "B"): Fraction(1, 2)}),
    LLCExperiment(("B",), {("B", "A"): Fraction(1, 3)}),
)
result = solve_llc_direct_effects(("A", "B"), experiments)
assert {(a, b): value for a, b, value in result.coefficients} == {
    ("A", "B"): Fraction(1, 2), ("B", "A"): Fraction(1, 3),
}
assert result.unresolved == ()
```

## Predict and choose under a supplied causal model

| Published result | CGA operation and example |
| --- | --- |
| Subbaswamy–Schulam–Saria, AISTATS 2019, [Figure 2(a)](https://proceedings.mlr.press/v89/subbaswamy19a/subbaswamy19a.pdf#page=5) · [Algorithm 2](https://proceedings.mlr.press/v89/subbaswamy19a/subbaswamy19a.pdf#page=6) | `graph_surgery_candidates` takes a DAG or ADMG, a prediction target, and declared mutable mechanisms. It returns normalized symbolic candidates with explicit interventions and conditioning sets. Figure 2(a) requires treating prediction target `T` as an action and normalizing over `T`. [Regression](../../tests/python/test_graph_surgery.py) |
| Lee–Bareinboim, NeurIPS 2020, [Definition 1](https://proceedings.neurips.cc/paper_files/paper/2020/file/61a10e6abb1149ad9d08f303267f9bc4-Paper.pdf#page=4) · [Theorem 1](https://proceedings.neurips.cc/paper_files/paper/2020/file/61a10e6abb1149ad9d08f303267f9bc4-Paper.pdf#page=5) | `policy_induced_graph` replaces incoming action mechanisms by policy information edges. `mixed_policy_redundancy` reports a missing reward path or a graphical context-separation witness for a supplied policy scope. [Regression](../../tests/python/test_mixed_policy_graph.py) |
| Branchini et al., AISTATS 2023, [Equation (7)](https://proceedings.mlr.press/v206/branchini23a/branchini23a.pdf#page=4) | `causal_entropy_score` uses supplied finite graph and optimal-reward hypotheses, a posterior, and action outcome likelihoods to compute joint information per cost. A completely informative outcome gives one bit of information, expressed in nats. [Regression](../../tests/python/test_finite_causal_information.py) |
| Yabe et al., ICML 2018, §3 and Equation (8). [Paper](https://proceedings.mlr.press/v80/yabe18a/yabe18a.pdf#page=5) | `propagating_bandit_probabilities` calculates parent-configuration coverage and reward from a binary DAG with exact local mechanism tables. `propagating_bandit_design_score` returns the maximum coverage-weighted variance term of Equation (8) across arms for a supplied mixture. [Regression](../../tests/python/test_propagating_bandit.py) |
| Zhang et al., NeurIPS 2023, §3.1 and Equations (2)–(3). [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/c9d9659d1d960b53e8121469ef1f2df5-Paper-Conference.pdf#page=4) | `multifidelity_information_score` uses a supplied joint finite posterior and observation likelihoods at the chosen fidelity. It marginalizes nuisance-fidelity states to score information per cost about the target. An experiment informative only about an independent nuisance fidelity has zero score. [Regression](../../tests/python/test_finite_causal_information.py) |

```python
from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, graph_surgery_candidates

graph = AcyclicDirectedBidirectedGraph.from_text("X -> T -> Y; X <-> T")
candidate, = graph_surgery_candidates(graph, target="T", mutable="X")
assert candidate.interventions == ("X", "T")
assert candidate.kernel_outcomes == ("Y",)
```

Each finite acquisition score takes a normalized posterior and a normalized observation law for each posterior state. The score reports information gain in nats and information gain per unit of the supplied action cost.

```python
from fractions import Fraction
from math import isclose, log
from causal_graph_algorithms import DAG, causal_entropy_score

graph = DAG.from_text("X -> Y")
posterior = {(graph, "low"): Fraction(1, 2), (graph, "high"): Fraction(1, 2)}
likelihoods = {(graph, "low"): {"b": 1}, (graph, "high"): {"a": 1}}
score = causal_entropy_score(posterior, likelihoods, cost=2)
assert isclose(score.information_per_cost, log(2) / 2)
```
