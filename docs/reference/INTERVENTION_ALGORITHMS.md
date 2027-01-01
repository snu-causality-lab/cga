# Graph algorithms for intervention design

Install the Python package using the [installation instructions](../../README.md#install). The operations below accept causal graphs, declared intervention targets, or explicit oracle feedback. The [quickstart](../QUICKSTART.md) shows how to create CGA graphs. For adaptive search from an observational CPDAG and ideal cut feedback, see [active causal discovery](ACTIVE_DESIGN.md).

For learning skeletons across contexts and recovering direct effects from experimental effects, see [discovery from graph and experiment oracles](EXPERIMENTAL_DISCOVERY.md).

Searches that reach a work limit report the exception or partial result specified for that operation. For design functions that can return `None`, that result means a completed search found no feasible design.

- `max_states` controls `find_minimum_cost_effect_design`, `find_minimum_cost_approximate_separating_design`, `possibly_optimal_intervention_sets`, and `MatchingInterventionState.from_support`.
- `max_extensions` controls `ida_parent_sets_with_knowledge` and `group_response_only_dag_extensions`. `possible_response_adjustments` uses `max_members` for MAGs and `max_subsets` for conditioning sets.
- `enumerate_intervention_cut_configurations` uses `max_configurations`. The assignment-cover operations use `max_requirements`, and `intervention_stability` uses `max_subsets`.

## Experiments for an effect or response

| Published result | CGA operation and reproducible check |
| --- | --- |
| Akbari–Etesami–Kiyavash, JMLR 2025, §4 and Figure 8. [Paper](https://www.jmlr.org/papers/volume26/22-1516/22-1516.pdf#page=15) | `find_minimum_cost_effect_design` searches allowed hard interventions for a multidistrict query and returns a gID formula and exact additive cost. In Figure 8 the optimum costs 2 with two regimes. Forbidding intervention on the query vertices raises the optimum to 10 with one regime. The design uses a free observational baseline and positive full kernels. [Regression](../../tests/python/test_effect_experiment_design.py) |
| Lee–Bareinboim, NeurIPS 2018, [Theorem 6 and Figure 4(a)](https://proceedings.neurips.cc/paper/2018/file/c0a271bc0ecb776a094786474322cb82-Paper.pdf#page=6) | `interventional_border` computes the territory and its boundary for a reward in an acyclic directed-bidirected graph. `possibly_optimal_intervention_sets` enumerates boundary fixed points. Figure 4(a) gives `{S,T}`, `{T,W}`, and `{T,W,X}`. [Regression](../../tests/python/test_causal_bandit_targets.py) |
| Lee–Bareinboim, AAAI 2019, [Propositions 2–3](https://cdn.aaai.org/ojs/4320/4320-13-7369-1-10-20190706.pdf#page=4) · [Theorem 4](https://cdn.aaai.org/ojs/4320/4320-13-7369-1-10-20190706.pdf#page=5) · [Figure 1](https://cdn.aaai.org/ojs/4320/4320-13-7369-1-10-20190706.pdf#page=2) | `possibly_optimal_intervention_sets(..., nonmanipulable=...)` marginalizes forbidden variables before finding fixed points. Figure 1 changes the available arms from `∅, {Z}` to `∅, {X}` when `Z` is nonmanipulable. [Regression](../../tests/python/test_causal_bandit_targets.py) |
| Gamella–Heinze-Deml, NeurIPS 2020, [Definition 2.1](https://proceedings.neurips.cc/paper_files/paper/2020/file/b197ffdef2ddc3308584dce7afa3661b-Paper.pdf#page=3) · [Definition 2.2](https://proceedings.neurips.cc/paper_files/paper/2020/file/b197ffdef2ddc3308584dce7afa3661b-Paper.pdf#page=4) · [§4](https://proceedings.neurips.cc/paper_files/paper/2020/file/b197ffdef2ddc3308584dce7afa3661b-Paper.pdf#page=5) | `intervention_stability` takes a DAG, a response, and context-to-target sets. It computes graph-stable covariate sets, exact ratios, and the paper's ratio-based candidate filter. A changed parent can force inclusion and a changed child can forbid it. Population interpretation uses the paper's stability-faithfulness conditions. [Regression](../../tests/python/test_intervention_stability.py) |
| Wang et al., ICML 2020, [Definition 1](https://proceedings.mlr.press/v119/wang20w/wang20w.pdf#page=3) · [Algorithm 1](https://proceedings.mlr.press/v119/wang20w/wang20w.pdf#page=4) · [Algorithm 2](https://proceedings.mlr.press/v119/wang20w/wang20w.pdf#page=5) | `minimal_parental_backdoor_set` prunes the parents of an ancestral treatment using DAG separation. `group_response_only_dag_extensions` enumerates bounded CPDAG completions and summarizes their common incident arrows. A group with `None` represents no directed path to the response and `()` represents empty adjustment. Linking the groups to experimental response distributions requires interventional faithfulness. [Regression](../../tests/python/test_response_only_dag.py) |
| Wang–Zhou, NeurIPS 2021, [Definition 1 and Proposition 1](https://proceedings.neurips.cc/paper_files/paper/2021/file/7e7e69ea3384874304911625ac34321c-Paper.pdf#page=3) · [Definition 2 and Figure 1](https://proceedings.neurips.cc/paper_files/paper/2021/file/7e7e69ea3384874304911625ac34321c-Paper.pdf#page=4) | `response_adjustment_for_mag` and `possible_response_adjustments` compute graphical D-SEP and minimal conditioning sets on a MAG or a `ClosedPAG` with bounded completions. Pass known unconfounded arrows as `pure_edges=(("X", "Y"),)`. Figure 1 gives D-SEP sets `AB`, `ABC`, `B` and minimal sets `B`, `BC`, `B`. Causal interpretation assumes positivity and absence of selection bias. [Regression](../../tests/python/test_response_only_adjustment.py) |

For effect design, `target` is the set $S$ in $P(S\mid do(V\setminus S))$. `allowed` restricts variables that may appear in an experiment and omitted costs default to one.

```python
from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, find_minimum_cost_effect_design

graph = AcyclicDirectedBidirectedGraph.from_text("A -> B; A <-> B")
plan = find_minimum_cost_effect_design(graph, target="B", costs={"A": 2}, allowed=("A",))
assert plan is not None
assert plan.targets == (("A",),)
assert plan.total_cost == 2
```

## Response-only ACIC with exact feedback

`run_response_only_acic` takes a `ClosedPAG`, a response label, and an oracle receiving the next treatment and its candidate minimal conditioning sets. The bounded reference search retains directed/bidirected MAG members and possible purities of their outgoing treatment arrows. It ranks unresolved possible ancestors by the number of circles at their own endpoints, with ties in input vertex order. It returns common marks, common pure arrows, the experiment trace, and any remaining treatments after the intervention budget. [Wang–Zhou, §3.1](https://proceedings.neurips.cc/paper_files/paper/2021/file/7e7e69ea3384874304911625ac34321c-Paper.pdf#page=3) · [§3.3](https://proceedings.neurips.cc/paper_files/paper/2021/file/7e7e69ea3384874304911625ac34321c-Paper.pdf#page=5) · [§3.4](https://proceedings.neurips.cc/paper_files/paper/2021/file/7e7e69ea3384874304911625ac34321c-Paper.pdf#page=7) · [Algorithm 2](https://proceedings.neurips.cc/paper_files/paper/2021/file/7e7e69ea3384874304911625ac34321c-Paper.pdf#page=8)

- `ResponseOnlyFeedback("no_directed_effect")` certifies that the treatment is outside the response's directed ancestors. Equality of response distributions alone can occur with a directed path even under observational faithfulness, so the oracle must supply the ancestry premise for this update.
- `ResponseOnlyFeedback("matched", conditioning_set)` gives one offered minimal conditioning set for the true state. Interpreting a matched interventional distribution this way uses Assumption 1.
- `ResponseOnlyFeedback("gbc_failure")` reports a directed effect whose generalized back-door criterion fails.

The callback supplies these exact classifications. The program implements MAG and purity filtering in place of the paper's statistical distance threshold and local orientation procedure. Candidate purity assignments are graphical hypotheses. Using them as candidate latent-variable models requires a separate realizability argument.

`budget` limits feedback calls and defaults to `None` for no feedback-call limit. Reaching it returns the current result with any remaining treatments. `max_members=10_000` counts the full MAG class before filtering for no selection. Exceeding it raises `MAGListingResourceLimitError`. `max_purity_states=100_000` and `max_subsets=100_000` count treatment-specific purity assignments and conditioning-set checks across the entire run. Exceeding either raises `SearchBudgetExceeded`. Incompatible feedback raises `GraphValidationError`. All four limits accept nonnegative integers. Invalid `max_members` raises `MAGListingDomainError`, and other invalid limits raise `GraphValidationError`.

```python
from causal_graph_algorithms import (
    ClosedPAG, Mark, MaximalAncestralGraph, ResponseOnlyFeedback, run_response_only_acic,
)

pag = ClosedPAG.from_mag(MaximalAncestralGraph.from_text("X -> Y"))

def observe(treatment, conditioning_sets):
    assert treatment == "X" and conditioning_sets == ((),)
    return ResponseOnlyFeedback("matched", ())

result = run_response_only_acic(pag, "Y", observe)
assert result.refinement.edge("X", "Y") == (Mark.TAIL, Mark.ARROW)
assert result.pure_edges == (("X", "Y"),)
```

The Figure 5 regression applies the first intervention on `X` with the matched set `{T}` and checks the newly fixed mark and purity. [Appendix F, Figure 5](https://papers.nips.cc/paper_files/paper/2021/file/7e7e69ea3384874304911625ac34321c-Supplemental.pdf#page=33) · [Regressions](../../tests/python/test_response_only_acic.py)

## Compare and combine intervention regimes

| Published result | CGA operation and reproducible check |
| --- | --- |
| Triantafillou–Tsamardinos, JMLR 2015, Definition 11 and Theorem 14. [Paper](https://www.jmlr.org/papers/volume16/triantafillou15a/triantafillou15a.pdf#page=16) | `find_hard_intervention_regime_mismatches` mutilates a proposed DAG or ADMG, marginalizes to each measured set, and checks Markov equivalence with the supplied MAG. The second regime distinguishes a chain from a fork through a cut edge. The paper assumes intervention targets are measured in their regime. CGA's graph projection also accepts hidden targets. [Regression](../../tests/python/test_hard_intervention_compatibility.py) |
| Yang–Katcoff–Uhler, ICML 2018, Example 3.13 and Theorem 3.14. [Paper](https://proceedings.mlr.press/v80/yang18a/yang18a.pdf#page=4) | `general_intervention_markov_equivalent` compares DAGs under conservative general interventions. With no observational regime it considers unions with each reference target set. The two edge directions in Example 3.13 are equivalent under regimes `{A}` and `{B}`. [Regression](../../tests/python/test_general_intervention_equivalence.py) |
| Mooij–Magliacane–Claassen, JMLR 2020, Proposition 42. [Paper](https://www.jmlr.org/papers/volume21/17-123/17-123.pdf#page=99) | `jci123_context_skeleton` builds context restrictions. For `jci123_direct_targets`, provide the FCI-JCI123 DPAG as an `EndpointMarkedGraph` and set `context` to its context labels. Proposition 42 assumes an acyclic faithful SCM and JCI Assumptions 0–3. Each `ContextTargetReadout` gives `confirmed_targets`, `confirmed_non_targets`, and `unresolved` for one context. The Figure 44 regression leaves `X1` and `X2` unresolved despite the two arrows out of `C`. It adds an isolated `D` and confirms it is a non-target. [Regression](../../tests/python/test_joint_causal_inference.py) |
| Squires–Wang–Uhler, UAI 2020, [§3.2](https://proceedings.mlr.press/v124/squires20a/squires20a.pdf#page=4) · [§4.2](https://proceedings.mlr.press/v124/squires20a/squires20a.pdf#page=5) · [Definition 1](https://proceedings.mlr.press/v124/squires20a/squires20a.pdf#page=6) | `infer_intervention_targets` returns one inferred target set per declared regime. Its callback receives a zero-based regime index, a vertex and its candidate parents, and returns `True` for invariance relative to observation. `intervention_covered_edges` uses the known targets and the same callback. A two-vertex DAG checks a change at the covered arrow's source. [Regression](../../tests/python/test_ut_igsp.py) |
| Zhou–Elahi–Kocaoglu, NeurIPS 2024, Algorithm 3. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/113e6f1d94af5df4f306fbcb3f82339f-Paper-Conference.pdf#page=18) | `enumerate_intervention_cut_configurations` computes exact cut orientations and multiplicities on one connected undirected chordal CPDAG. It uses Meek closure and extension counts. A triangle with one target has four outcomes with counts `2,2,1,1`. [Regression](../../tests/python/test_intervention_cut_configurations.py) |
| Dai et al., ICLR 2025, [§3.3](https://proceedings.iclr.cc/paper_files/paper/2025/file/9edce07129d2ec4c511a8783eb3d81b5-Paper-Conference.pdf#page=6) · [Figure 3](https://proceedings.iclr.cc/paper_files/paper/2025/file/9edce07129d2ec4c511a8783eb3d81b5-Paper-Conference.pdf#page=5) · [Figure 4](https://proceedings.iclr.cc/paper_files/paper/2025/file/9edce07129d2ec4c511a8783eb3d81b5-Paper-Conference.pdf#page=7) | `interventional_twin_graph` builds the single-intervention twin DAG with a supplied selection sink. `project_interventional_twin_graph` conditions on that selection and marginalizes the basal copies and shared noise. The clinic example checks tails induced by selection. [Regression](../../tests/python/test_selection_intervention_twin.py) |

```python
from causal_graph_algorithms import (
    CPDAG, DAG, EndpointMarkedGraph,
    enumerate_intervention_cut_configurations, general_intervention_markov_equivalent,
)

left, right = DAG.from_text("A -> B"), DAG.from_text("B -> A")
assert general_intervention_markov_equivalent(left, right, targets=(("A",), ("B",)))

triangle = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; A --- C; B --- C"))
outcomes = enumerate_intervention_cut_configurations(triangle, targets=("A",), max_configurations=16)
assert sorted(row.dag_count for row in outcomes) == [1, 1, 2, 2]
assert sum(row.prior_mass for row in outcomes) == 1
```

## Constrained designs and cyclic candidates

| Published result | CGA operation and reproducible check |
| --- | --- |
| Acharya et al., NeurIPS 2018, Definition 1 and Lemma 2. [Paper](https://proceedings.neurips.cc/paper_files/paper/2018/file/78631a4bb5303be54fa1cfdcb958c00a-Paper.pdf#page=7) | `assignment_covering_intervention_design` builds a finite cover from all required outside-parent assignments. `uncovered_intervention_assignments` reports district subsets and parent values left uncovered. For `A → B ↔ C`, a binary design needs both assigned values of `A` while `B,C` remain untouched. The construction uses a bounded exact list of requirements. [Regression](../../tests/python/test_assignment_and_approximate_design.py) |
| Addanki–McGregor–Musco, ALT 2021, Definition 7. [Paper](https://proceedings.mlr.press/v132/addanki21a/addanki21a.pdf#page=8) | `find_minimum_cost_approximate_separating_design` optimizes the finite binary-column objective for any undirected skeleton. The missed-edge count must be strictly below `epsilon * n**2`. With one intervention on a five-cycle, `epsilon=Fraction(1, 25)` is infeasible and `Fraction(2, 25)` allows one missed edge. [Regression](../../tests/python/test_assignment_and_approximate_design.py) |
| Sharifian–Salehkaleybar–Kiyavash, NeurIPS 2025, §§4.2 and 6–7. [Paper and supplement](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5c1188ceaf1c61646a549062b1279729-Abstract-Conference.html) | `MatchingInterventionState` accepts the bipartite support of `I - W_ICA` specified in Appendix A.4. It computes uniform exact matching counts, chooses by expected eliminated matchings, and restricts candidates to a revealed row. The diagonal plus a three-cycle has two matchings and any column distinguishes them. [Regression](../../tests/python/test_matching_intervention.py) |

In Sharifian et al., §4.2 prints `W_ICA[i, j]` in the edge rule, while the admissible permutations preserve a nonzero diagonal of `I - W_ICA`. The diagonal-only support is a regression for this distinction. [Section 4.2](https://proceedings.neurips.cc/paper_files/paper/2025/file/5c1188ceaf1c61646a549062b1279729-Paper-Conference.pdf#page=5)

```python
from causal_graph_algorithms import MatchingInterventionState

state = MatchingInterventionState.from_support(
    ("r1", "r2", "r3"), {"A": ("r1", "r3"), "B": ("r1", "r2"), "C": ("r2", "r3")},
)
assert state.choose_intervention() == "A"
assert state.expected_eliminations("A") == 1
assert state.observe("A", "r3").matching_count == 1
```

## Learn a cyclic graph in two stages

Mokhtarian et al. start with an undirected supergraph of the true skeleton in a fully observed simple structural causal model. A complete graph is a valid starting point. `plan_colored_interventions` chooses a batch in which each endpoint of a skeleton edge is targeted while the other is passive in some experiment. `learn_cyclic_reachability` uses its marginal independence answers to find reachability and strongly connected components. `plan_lifted_interventions` plans a second batch from those components, and `learn_cyclic_graph` uses new independence answers to recover the arrows. [JMLR 2023, Algorithms 1–2](https://jmlr.org/papers/v24/22-1425.html)

The oracle receives a target tuple and a `CIStatement`. Return `True` for independence under that regime. The paper assumes full-support, independently randomized hard interventions and CI answers that agree with d- or σ-separation in each intervention graph. Here the true graph simulates the answers. In a real experiment, obtain the answers for the first batch before planning the second.

```python
from causal_graph_algorithms import (
    DirectedBidirectedGraph, EndpointMarkedGraph,
    learn_cyclic_graph, learn_cyclic_reachability,
    plan_colored_interventions, plan_lifted_interventions, sigma_separated_sets,
)

skeleton = EndpointMarkedGraph.from_text("A --- B; B --- C")
truth = DirectedBidirectedGraph(
    nodes=skeleton.nodes, directed=(("A", "B"), ("B", "A"), ("B", "C"))
)

def independent(targets, statement):
    regime = DirectedBidirectedGraph(
        nodes=truth.nodes, directed=((a, b) for a, b in truth.directed if b not in targets)
    )
    return sigma_separated_sets(regime, statement.left, statement.right, statement.given)

first = plan_colored_interventions(skeleton)
state = learn_cyclic_reachability(skeleton, first, independent)
assert state.components == (("A", "B"), ("C",))
second = plan_lifted_interventions(state)
assert learn_cyclic_graph(state, second, independent) == truth
```

On Figure 5, the four colored experiments of Example 5 give an auxiliary graph with 18 arrows and out-neighbors `{X3, Y2}` for `X2`. Twelve separate singleton experiments reproduce the extra arrows in the printed panel 5(c). Example 7's lifted batch recovers the graph in panel 5(a). With a supplied skeleton supergraph, an acyclic auxiliary graph can include shortcuts. In that case the second batch uses the observational regime, represented by an empty target. [Figure 5](https://jmlr.org/papers/volume24/22-1425/22-1425.pdf#page=16) · [Example 5](https://jmlr.org/papers/volume24/22-1425/22-1425.pdf#page=15) · [Example 6](https://jmlr.org/papers/volume24/22-1425/22-1425.pdf#page=17) · [Example 7](https://jmlr.org/papers/volume24/22-1425/22-1425.pdf#page=18) · [Regressions](../../tests/python/test_cyclic_experiment_design.py)

## Graph operations for checking a learned structure

| Published result | CGA operation and reproducible check |
| --- | --- |
| Chickering, UAI 1995, Find-Edge and Theorem 2. [Paper](https://www.maxchickering.com/publications/uai95.pdf#page=4) | `covered_edge_reversal_path` computes a shortest sequence between equivalent DAGs. Reversing a three-vertex chain uses two covered reversals, each preserving its equivalence class. [Regression](../../tests/python/test_graph_learning_tools.py) |
| Fang–He, UAI 2020, Algorithm 5 and Figure 2. [Paper](https://proceedings.mlr.press/v124/fang20a.html) | `ida_parent_sets_with_knowledge` checks direct-edge and forbidden-ancestry constraints against bounded CPDAG completions. The admissible full parent sets in Figure 2 are `{C}`, `{B,C}`, and `{A,B,C}`, including the compelled parent `C`. [Regression](../../tests/python/test_graph_learning_tools.py) |
| Wienöbst–Bannach–Liśkiewicz, UAI 2021, Figure 4 and Lemma 4.7. [Paper](https://proceedings.mlr.press/v161/wienobst21a.html) | `find_incremental_dag_extension` maintains potential sinks as edges are removed. The max-degree variant uses a heap for deterministic ties. An undirected chordless four-cycle has no consistent extension, while its triangulation has one. [Regression](../../tests/python/test_graph_learning_tools.py) |
| Henckel–Würtzen–Weichwald, UAI 2024, Definition 5 and Appendix D.4. [Paper](https://proceedings.mlr.press/v244/henckel24a.html) | `parent_adjustment_identification_distance` returns the parent-strategy failure count and the ordered query witnesses for DAGs or CPDAGs. With truth `Y → X` and an empty guess, the guessed `P(Y|X)` for intervention on `X` is a failure. [Regression](../../tests/python/test_graph_learning_tools.py) |
| Madaleno–Misra–Markham, CLeaR 2026, Definitions 1 and 8. [Paper](https://proceedings.mlr.press/v323/madaleno26b.html) | `interventional_ancestry_coarsening` groups a supplied DAG's vertices by equal sets of intervened reflexive ancestors, and returns the directed edges between clusters. For `X → A → B` and `X → C`, target `A` gives clusters `{X,C}` and `{A,B}`. [Regression](../../tests/python/test_graph_learning_tools.py) |
