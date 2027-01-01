# Active causal discovery

Start from a validated observational `CPDAG` for a fully observed DAG. The perfect-intervention search uses known targets and ideal feedback giving the direction of every edge with exactly one endpoint targeted. Supply the feedback from your experiment or simulator. The graph algorithms use its directions directly.

For experiments aimed at identifying an effect, comparisons across measured subsets, and selection or cyclic graphs, see [graph algorithms for intervention design](INTERVENTION_ALGORITHMS.md).

## Choose and apply the next perfect experiment

`PerfectInterventionState.from_cpdag(graph, max_dags=100_000)` enumerates the observational class. A state keeps its `dag_count` and `essential_graph`. `partition(targets)` returns each possible joint outcome, its DAG count and the corresponding essential graph. `observe(targets, cut_orientations)` forms a new state and raises `GraphValidationError` for incompatible feedback. `max_dags` bounds the initial enumeration and raises `SearchBudgetExceeded` when exceeded.

Supply one target set per experiment. Both `("A", "B")` and `(("A",), ("B",))` describe two separate singleton experiments. `(("A", "B"),)` describes one joint experiment and gives no cut orientation for the edge between its targets. Pass one sequence of crossing-edge orientations per experiment in target order.

`choose_singleton_intervention` accepts `"minimax"` for the smallest worst-case class, `"entropy"` for maximum entropy of the outcome under uniform DAG weights, or `"opt_single"` for the fewest worst-case undirected edges. The last computes the OptSingle objective by enumerating the current candidates. The function returns `None` once one DAG remains. `score_single_interventions` gives all three scores in vertex order. [He and Geng, §4.3](https://www.jmlr.org/papers/volume9/he08a/he08a.pdf#page=13) · [Hauser and Bühlmann, Eq. (1) and Figure 3](https://people.math.ethz.ch/~peterbu/Files/Manuscripts/active-learning.pdf#page=6)

```python
from causal_graph_algorithms import (
    CPDAG, EndpointMarkedGraph, PerfectInterventionState, choose_singleton_intervention,
)

graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; B --- C; C --- D"))
state = PerfectInterventionState.from_cpdag(graph)
target = choose_singleton_intervention(state)
assert target == "B"
assert sorted(result.dag_count for result in state.partition((target,))) == [1, 1, 2]

# The experiment reveals B → A and C → B.
updated = state.observe((target,), ((("B", "A"), ("C", "B")),))
assert updated.dag_count == 2
assert choose_singleton_intervention(updated) == "C"
```

The He–Geng Figure 3 replay uses Table 5's five counts `(6, 1, 1, 2, 2)` for `V4`. Their entropy under the paper's equation is approximately 1.3580 nats. The printed value is 1.3480. Table 7's tree replay includes the singleton outcome in which the target is itself the root. The OptSingle Figure 3 replay yields the published target sequence `5, 2, 3`. Its middle score row counts one fewer undirected edge for each candidate than the printed row. [He–Geng Table 5](https://www.jmlr.org/papers/volume9/he08a/he08a.pdf#page=14) · [He–Geng Table 7](https://www.jmlr.org/papers/volume9/he08a/he08a.pdf#page=15) · [OptSingle Figure 3](https://people.math.ethz.ch/~peterbu/Files/Manuscripts/active-learning.pdf#page=6)

`count_interventional_dags(dag, targets)` takes a representative DAG and a conservative regime collection, such as `[(), ("A",)]` with an observational regime. It constructs the I-essential graph and counts the independent undirected chordal components with Clique-Picking. [Wienöbst, Bannach and Liśkiewicz, Theorem 5](https://www.jmlr.org/papers/volume24/22-0495/22-0495.pdf#page=9) · [Figure 3](https://www.jmlr.org/papers/volume24/22-0495/22-0495.pdf#page=8)

## Plan a batch

`greedy_singleton_design(state, budget)` picks separate singleton experiments by exact mean new orientations over the current class. It stops when the gain is zero. Adding experiments can only maintain or increase the mean orientation count. The OCS companion records the correction to the printed inequality in Lemma 1. [Ghassami et al., ICML 2018](https://proceedings.mlr.press/v80/ghassami18a.html) · [OCS companion](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/ghassami-et-al-2018-budgeted-experiment-design.md)

`greedy_entropy_intervention_design(state, budget=..., max_target_size=...)` uses the Separating System Greedy selection rule with exact outcome masses under uniform weights on compatible DAGs. The default experiment pool comes from `bounded_separating_system`. Pass `candidate_targets` to supply a different pool. The result includes the chosen batch and its joint entropy in nats. [Sussex, Uhler and Krause, §4.2](https://proceedings.neurips.cc/paper/2021/file/06d5ae105ea1bea4d800bc96491876e9-Paper.pdf#page=7)

```python
from causal_graph_algorithms import (
    CPDAG, EndpointMarkedGraph, PerfectInterventionState, greedy_entropy_intervention_design,
)

graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; A --- C; B --- C"))
state = PerfectInterventionState.from_cpdag(graph)
plan = greedy_entropy_intervention_design(
    state, budget=2, max_target_size=2, candidate_targets=(("A", "B"), ("A",), ("C",)),
)
assert plan.targets == (("A", "B"), ("A",))
assert len(state.partition(plan.targets)) == 6
```

`bounded_separating_system(nodes, max_target_size=k)` constructs fixed size-limited experiments separating every unordered pair. `bounded_chordal_intervention_targets(skeleton, max_target_size=k)` uses the chordal skeleton, splitting color classes of a minimum vertex cover into batches of at most `k`. It minimizes the total number of manipulated vertices at unit cost. The number of experiments can differ from the minimum. In the double star with two leaves per center and 31 isolated vertices, a cap of three gives two experiments by Algorithm 2 and one in an optimal design, outside the factor printed in Theorem 11. [Shanmugam et al., Lemma 1](https://proceedings.neurips.cc/paper_files/paper/2015/file/b865367fc4c0845c0682bd466e6ebf4c-Paper.pdf) · [Lindgren et al., Algorithm 2 and Theorem 11](https://proceedings.neurips.cc/paper_files/paper/2018/file/ba3e9b6a519cfddc560b5d53210df1bd-Paper.pdf#page=7)

`minimum_ordered_pair_intervention_targets(nodes)` uses an antichain of intervention signatures. `uncovered_ordered_pairs(nodes, targets=..., required_pairs=...)` checks for an experiment that targets the first vertex and leaves the second untargeted for each required pair. Omitting `required_pairs` checks all distinct ordered pairs. [Hyttinen, Eberhardt and Hoyer, §4.2](https://jmlr.org/papers/volume14/hyttinen13a/hyttinen13a.pdf#page=10)

### Plan a cost-constrained singleton batch

`find_budgeted_singleton_design` takes a connected undirected `CPDAG` and a total budget. Supply nonnegative integer or `Fraction` costs by vertex. The function chooses a fixed batch of separate singleton experiments that maximizes the minimum number of oriented edges over the possible outcomes. It breaks ties by cost, number of experiments, and vertex order. The search uses the recursion in Eq. (4) and raises `SearchBudgetExceeded` if it reaches `max_states`. [LazyIter, §5.2](https://proceedings.mlr.press/v119/ahmaditeshnizi20a/ahmaditeshnizi20a.pdf#page=7)

```python
from causal_graph_algorithms import CPDAG, EndpointMarkedGraph, find_budgeted_singleton_design

graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("A --- B; A --- C; B --- C"))
plan = find_budgeted_singleton_design(graph, budget=2, costs={"C": 3})
assert plan.targets == (("A",), ("B",))
assert plan.total_cost == 2
assert plan.guaranteed_orientations == 3
```

Each tuple in `plan.targets` is one experiment. A joint experiment on `A` and `B` leaves their common edge undirected on this triangle. Algorithm 4's implementation follows Eq. (4) on the current induced subgraph and assigns zero to an empty experiment batch. The paper's pseudocode returns a set of targets on line 12. [Regression and authors' seven-vertex example](../../tests/python/test_lazyiter_design.py)

## Choose a separator after feedback

`choose_clique_separator_interventions(state)` selects a balanced clique separator in each unresolved component. Its tuple lists separate singleton experiments. Update the state with their feedback before choosing the next batch. `choose_r_adaptive_interventions(state, rounds=r, round_index=i)` uses balanced clique-tree partitioning with round indices starting at zero. The result lists vertex labels for separate singleton experiments. In the current round it selects every vertex of a clique component. Its final planned round targets all vertices incident to an unresolved line. [Choo, Shiragur and Bhattacharyya, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/5340b0c0b76dc0115f5cc91c20c1251d-Abstract-Conference.html) · [Choo and Shiragur, UAI 2023, Algorithm 2](https://proceedings.mlr.press/v216/choo23a/choo23a.pdf#page=8)

For an undirected tree CPDAG, `select_tree_root_intervention` uses a central vertex of the remaining candidate subtree under a uniform prior. Its feedback is the target's parent, with `None` indicating the target itself is the root. `update_tree_root_candidates` returns the corresponding branch. [Greenewald et al., Algorithm 2](https://proceedings.neurips.cc/paper_files/paper/2019/file/5ee5605917626676f6a285fa4c10f7b0-Paper.pdf#page=6)

`weighted_atomic_intervention_search(state, observe_cut, costs=...)` runs clique separator selection and ResolveDangling. The callback receives a singleton target tuple and returns its oriented crossing edges. The run includes the executed targets, their total cost, and the final state. `worst_case_atomic_verification_cost` takes the maximum of candidate-wise minimum verification costs, the benchmark in Eq. (2) for an observational state. [Choo and Shiragur, ICML 2023](https://proceedings.mlr.press/v202/choo23b.html)

`directed_clique_decomposition(dag)` takes a known connected moral DAG and returns the directed clique graph, a chosen clique tree, its bidirected-component contraction, and residual DAGs. These are the graph structures used by the DCT policy once its clique orientations are available. The tests check a contraction with no arrow-meets in Figure 3 and the residuals in Figure 4. [Squires et al., Definitions 1–6 (PDF pp. 3–5)](https://proceedings.neurips.cc/paper_files/paper/2020/file/f57bd0a58e953e5c43cd4a4e5af46138-Paper.pdf#page=3) · [Figure 4](https://proceedings.neurips.cc/paper_files/paper/2020/file/f57bd0a58e953e5c43cd4a4e5af46138-Paper.pdf#page=5)

`orient_directed_clique_graph(state)` reports the partially oriented clique graphs inferred from the current state. `learn_dag_with_clique_policy(state, oracle)` uses separate singletons for each clique intervention, then orients the contracted residuals. The policy requires intersection-incomparable clique graphs. It reports the targets in each phase and the final DAG. [Squires et al., Algorithms 1–2 and Definition 8](https://proceedings.neurips.cc/paper_files/paper/2020/file/f57bd0a58e953e5c43cd4a4e5af46138-Paper.pdf#page=6)

`bounded_chordal_intervention_search(state, observe_cut, max_target_size=k)` starts from an all-undirected observational CPDAG. It uses color classes and bichromatic-tree scores to propose experiments of at most `k` vertices. The per-color quota is rounded down to stay within the cap, and updates use the bounded exact DAG state. [Shanmugam et al., §4.3 and Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2015/file/b865367fc4c0845c0682bd466e6ebf4c-Paper.pdf#page=7)

`find_meek_separator(state, oracle, rng=...)` finds a separator of at most two singleton vertices for the largest unresolved component. The oracle takes a singleton target tuple and supplies the directed cut edges. The result exposes both the separator and the list of experiments actually performed. `search_target_arrows` repeats the step only in components with unresolved requested edges and returns their determined orientations. [Shiragur, Zhang and Uhler, Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/985786d06c1e45e9e8c65f7aca3547e4-Paper-Conference.pdf#page=7) · [Algorithm 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/985786d06c1e45e9e8c65f7aca3547e4-Paper-Conference.pdf#page=8)

## Verify a candidate DAG

`covered_edges(dag)` finds arrows `u → v` with `Pa(v) = Pa(u) ∪ {u}`. `find_minimum_atomic_verifying_set(dag, costs=..., prior_targets=...)` solves the weighted vertex cover on the still-unoriented covered edges. It assumes an observational baseline and that the supplied DAG agrees with prior outcomes. With `target_edges=...`, it minimizes cost for confirming the specified arrows in that DAG, using a weighted DP on the paper's Hasse-tree intervals. Costs are nonnegative integers or `Fraction` values and default to one. The targets are separate singleton experiments. [Choo, Shiragur and Bhattacharyya, Theorems 9 and 13](https://proceedings.neurips.cc/paper_files/paper/2022/file/5340b0c0b76dc0115f5cc91c20c1251d-Paper-Conference.pdf) · [Choo and Shiragur, AISTATS 2023](https://proceedings.mlr.press/v206/choo23a/choo23a.pdf#page=6)

```python
from causal_graph_algorithms import DAG, covered_edges, find_minimum_atomic_verifying_set

dag = DAG.from_text("A -> B; B -> C")
assert covered_edges(dag) == (("A", "B"),)
plan = find_minimum_atomic_verifying_set(dag, costs={"A": 4})
assert plan.targets == ("B",)
assert plan.total_cost == 1
```

For stochastic off-target interventions, `off_target_verification_coverage` records the joint cut-edge outcomes and their marginal probabilities. Supply a mapping from attempted actions to exact distributions on realized target sets. `find_optimal_off_target_verifying_policy` uses a bounded exact Bellman calculation on remaining covered edges. It assumes independent draws per attempt and observed realized targets. The published approximation uses the same reduction with an LP. [Choo, Shiragur and Uhler, §4, Lemmas 9–10](https://proceedings.mlr.press/v238/choo24a/choo24a.pdf#page=5)

## Plan experiments with latent confounding

`plan_adjacent_latent_tests(dag)` takes the directed subgraph on observed vertices and groups its edges into induced matchings. Each group has a `see_targets` and a `do_targets` set for the paper's distribution comparisons. [Kocaoglu, Shanmugam and Bareinboim, Algorithm 5](https://proceedings.neurips.cc/paper/2017/file/291d43c696d8c3704cdbe0a72ade5f6c-Paper.pdf#page=9)

`find_strongly_separating_design(nodes, max_experiments=..., costs=...)` compares feasible cost-aware constructions with a constant-weight antichain. It returns `None` if the budget cannot support the ordered-pair condition. `p_colliders(dag, left, right, observed=..., max_states=...)` checks Definition 4.2 by simple-path search in an explicit DAG with semi-Markovian latent roots. A search beyond its work limit raises `SearchBudgetExceeded`. [Addanki et al., §§3–4](https://proceedings.mlr.press/v119/addanki20a/addanki20a.pdf)

## Rank experiments by local MAG marks

`rank_mag_local_interventions` takes a `ClosedPAG` and ranks the vertices by the entropy of an ideal observation of their incident marks. Each surviving MAG has equal weight. For a candidate vertex, MAGs with the same marks at that vertex form one outcome. The result lists the exact outcome counts and the entropy in nats. Ties follow the PAG's vertex order. Pass `endpoint_marks` to restrict the class using earlier results. [Wang, Du and Zhou, ICML 2025, §6, p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25y/wang25y.pdf#page=9)

```python
from causal_graph_algorithms import ClosedPAG, MaximalAncestralGraph, rank_mag_local_interventions

pag = ClosedPAG.from_mag(MaximalAncestralGraph.from_text("A -> B -> C; Isolated"))
scores = rank_mag_local_interventions(pag, max_members=20)
assert scores[0].vertex == "B"
assert scores[-1].vertex == "Isolated"
assert scores[-1].entropy == 0
```

The paper calls for maximizing entropy, while its displayed score is `sum(p * log(p))`. The implementation uses the standard Shannon score `-sum(p * log(p))`. The regression ranks an informative vertex above an isolated vertex and compares every outcome count to direct enumeration. The operation scores ideal graph feedback, so the mark observations are inputs to the experimental model. [Finite regressions](../../tests/python/test_pag_background_knowledge.py) · [Endpoint constraints and budgets](PAG_DISCOVERY.md#orient-endpoints-under-background-knowledge)

## Compare the Lean fixtures

From the CGA source root, use the environment from [installation](../../README.md#install) and the checked-in OCS JSON fixtures. The revisions below reproduce the comparison. `PYTHONPATH` selects the source in the current checkout. [CGA `059b442`](https://github.com/snu-causality-lab/cga/tree/059b44251fa6c24829fc2667f8b4084a0404d803) · [OCS fixtures at `37ca733`](https://github.com/snu-causality-lab/open-causal-science/tree/37ca7336ea96d55c6afb6bbab46b60aa107abf1b/replay/fixtures)

```sh
PYTHONPATH=python/src python -B tests/compare_lean_active_design.py /path/to/open-causal-science/replay/fixtures
```

The script reports agreement on 9 He–Geng cases, 4 OptSingle cases, 8 singleton-coverage cases, 21 verification and I-MEC cases, and 1 bounded-design case. To regenerate the JSON, run the Lean exporters named in the [OCS proof map](https://github.com/snu-causality-lab/open-causal-science/blob/37ca7336ea96d55c6afb6bbab46b60aa107abf1b/docs/cga.md#active-causal-discovery-fixtures).
