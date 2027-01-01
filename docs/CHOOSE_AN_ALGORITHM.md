# Choose an algorithm

Start with the query, the graph you have, and the distributions you can use.
Identification and recovery take graph and query inputs, with symbolic source
declarations where needed. Evaluating the returned formulas is a separate
step that uses the corresponding distributions.

## Prepare the graph

For a known DAG, use `DAG.from_text(text)`. For a known acyclic directed
mixed graph, use `AcyclicDirectedBidirectedGraph.from_text(text)`. In the
table, ADMG means that validated view and MAG means
`MaximalAncestralGraph`. Generic `graph_from_text` and `graph_from_json`
return raw topologies. Use the appropriate constructor, such as
`DAG.from_graph(raw)`, to check the topology before calling a routine that
requires a validated view.

For a DAG equivalence class, use `CPDAG.from_dag(dag)`. To validate a
class graph from text, parse it with `graph_from_text(text, family="endpoint-marked")`
and pass the result to `CPDAG.from_graph` or `MPDAG.from_graph`.
The MPDAG constructor checks closure under Meek's rules. Use
`meek_closure` when the orientations still need to be propagated.
`CausalPAG.from_mag(mag)` takes a MAG with no undirected edges.
[Graph views and conversions](reference/GRAPH_OPERATIONS.md)

## Match the task

- [Read or convert a graph](#read-or-convert-a-graph)
- [Learn or compare graph structure](#learn-or-compare-graph-structure)
- [Find adjustment sets and identify effects](#find-adjustment-sets-and-identify-effects)
- [Choose or compare experiments](#choose-or-compare-experiments)
- [Estimate an effect from data](#estimate-an-effect-from-data)

### Read or convert a graph

| Task | Graph and inputs | Entry point | Result |
| --- | --- | --- | --- |
| Test graphical separation | `DAG` for d-separation. DAG, ADMG, `AncestralGraph`, or MAG for m-separation. Supply two nonempty endpoint sets and a conditioning set, all pairwise disjoint. | `d_separated_sets`, `m_separated_sets`. [CI and oracles](reference/GRAPH_OPERATIONS.md#ci-values-oracles-and-graphoid-deductions) | Boolean separation for the supplied query. |
| Test σ-separation | `DirectedBidirectedGraph` (cycles allowed). Supply two nonempty endpoint sets and a conditioning set, all pairwise disjoint. | `sigma_separated_sets`. [σ-separation](reference/SIGMA_SEPARATION.md) | Boolean. |
| Test separation in a chain graph | `ChainGraph` with two nonempty endpoint sets and a conditioning set, all pairwise disjoint. | `lwf_separated_sets` or `amp_p_separated_sets`. [LWF](reference/CHAIN_GRAPHS.md#lwf-separation) · [AMP](reference/AMP_SEPARATION.md) | Boolean under the chosen interpretation. |
| Find an inclusion-minimal LWF separator | `ChainGraph`, two endpoints, and optionally an allowed set. | `find_minimal_lwf_separator`. [LWF separators](reference/LWF_SEPARATORS.md) | A separator within the allowed set, possibly empty, or `None`. |
| Compare the independences of two DAGs | Reference and candidate DAGs on the same labeled vertices. | `find_dag_independence_map_violation`. [Independence maps](reference/DAG_INDEPENDENCE_MAP.md) | A candidate CI that fails in the reference, or `None` when all hold. |
| Restrict an observational equivalence class to a subset | `CPDAG` and a possibly ancestral set. | `restrict_cpdag`. [CPDAG restriction](reference/GRAPH_OPERATIONS.md#restrict-a-cpdag-to-a-possibly-ancestral-set) | The CPDAG of the restricted representatives. |
| Restrict an observational equivalence class using tiers | `CPDAG` and a partition of its vertices from earliest to latest. | `tiered_mpdag`. [Tiered knowledge](reference/TIERED_MPDAG.md) | The MPDAG of the compatible DAGs, or `NoConsistentExtension`. |
| Compare directed graphs with feedback for d-Markov equivalence | Two directed graphs, possibly cyclic. | `cyclic_markov_equivalent`. [Cyclic equivalence](reference/CLAASSEN_DISCOVERY.md#cyclic-equivalence) | Equivalence under d-separation. |
| Build a MAG’s completed PAG | Validated MAG. | `gps_completed_pag`. [GPS](reference/CLAASSEN_DISCOVERY.md#greedy-pag-search-graph-operations) | Completed PAG endpoint topology. |
| Find a separator with eligibility constraints | DAG, ADMG, `AncestralGraph`, or MAG. Supply endpoints and any required or allowed vertices. | `find_m_separator`, `find_minimal_m_separator`, or `find_minimum_cost_m_separator`. [Separator search](reference/SEPARATOR_SEARCH.md) | A separator satisfying the constraints, or `SeparatorNotFound` when no separator exists within them. |
| Test separation or a do-calculus step on a cyclic cluster quotient | `CyclicClusterDAG` with a declared partition and typed cluster edges. | `cyclic_cluster_d_separated` or `check_cyclic_cluster_do_rule`. [Cyclic cluster quotients](reference/CLUSTER_DAGS.md#query-a-cyclic-cluster-quotient) | A Boolean for the graphical condition across compatible micrographs. |
| Propagate endpoint background knowledge | `ClosedPAG` and supplied tails or arrowheads. | `orient_mag_background_knowledge`. [PAG background knowledge](reference/PAG_DISCOVERY.md#orient-endpoints-under-background-knowledge) | A partially marked refinement with the source PAG and a compatible MAG count. |

### Learn or compare graph structure

| Task | Graph and inputs | Entry point | Result |
| --- | --- | --- | --- |
| Discover a skeleton from CI decisions | An ordered vertex list and a fixed Boolean CI oracle. | `pc_stable_skeleton`. [PC-stable](reference/PC_STABLE.md) | An undirected skeleton and a separating set per removed edge. |
| Learn an MPDAG with known arrows, adjacencies or nonadjacencies | Vertices, exact CI oracle and consistent background knowledge. | `pc_with_background_knowledge`. [PC-BK](reference/CLAASSEN_DISCOVERY.md#pc-with-background-knowledge) | Learned MPDAG and separating sets, including separators for the supplied nonadjacencies. |
| Screen out definite non-ancestors of target variables | Vertices, targets, and an oracle agreeing with the underlying DAG’s marginal d-separations. | `snap_zero`. [SNAP](reference/CLAASSEN_DISCOVERY.md#marginal-target-screening) | Retained variables and their partial graph. |
| Search for D-SEP links after bounded-degree adjacency search | Vertices, exact CI oracle and an upper bound on the true no-selection MAG’s maximum degree. | `fci_plus_oracle_skeleton`. [FCI+](reference/CLAASSEN_DISCOVERY.md#fci-d-sep-search) | Refined skeleton, separators and deleted D-SEP links. |
| Learn a Ψ-PAG with unknown soft targets | Ordered observed labels, a CI oracle, and a cross-regime invariance oracle. | `learn_psi_fci`. [Ψ-FCI](reference/SOFT_INTERVENTION.md#learn-a-ψ-pag-from-exact-oracles) | The orientation stages, separating sets, and comparison vertex labels. |
| Find changing modules from a context index | System and context labels and a fixed Boolean CI oracle. | `cdnod_oracle_skeleton`. [Oracle skeleton searches](reference/EXPERIMENTAL_DISCOVERY.md#learn-a-skeleton-or-check-its-constraints) | A skeleton and the context-adjacent system variables. |
| Read off direct context targets | FCI-JCI123 DPAG as an `EndpointMarkedGraph` and context labels. Assume faithfulness and an acyclic SCM satisfying JCI 0–3. | `jci123_direct_targets`. [Context targets](reference/INTERVENTION_ALGORITHMS.md#compare-and-combine-intervention-regimes) | For each context, confirmed targets, confirmed non-targets, and unresolved system vertices. |
| Discover relations between declared clusters | `ClusterPartition` and a whole-cluster CI oracle. | `learn_cloc` or `learn_lccloc` when allowing latent confounding. [Cluster discovery](reference/CLUSTER_DAGS.md#learn-from-an-exact-cluster-ci-oracle) | A cluster skeleton, observed CI contrasts, and guarded orientations. |
| Select anchors and apply nonancestry marks | CI oracle, anchor candidates, targets, and known target-to-anchor nonancestry. | `anchor_fci_graph_stage`. [AnchorFCI stages](reference/PAG_DISCOVERY.md#select-anchors-and-seed-nonancestry-marks) | Retained anchors, majority votes, and a skeleton with seeded arrowheads. |
| Compare PAG candidates using CI evidence | Closed PAGs or MAG representatives, with posterior CI probabilities. | `score_dc_fci_pag` or `rank_dc_fci_candidates`. [dcFCI scores](reference/PAG_DISCOVERY.md#score-and-rank-supplied-dcfci-candidates) | Fréchet intervals and candidate ranking by upper bound. |
| Update graph candidates from expert reports | Ancestral graphs, prior weights, and reports with fixed accuracy. | `update_ancestral_graph_weights` and `rank_ancestral_expert_queries`. [Expert feedback](reference/PAG_DISCOVERY.md#update-ancestral-graph-candidates-from-expert-answers) | Candidate probabilities or a pair ranking by expected posterior entropy. |

### Find adjustment sets and identify effects

| Task | Graph and inputs | Entry point | Result |
| --- | --- | --- | --- |
| Test local amenability or compute a graphical O-set | CPDAG and one treatment–outcome pair. The O-set requires amenability and a possibly causal path. | `load_amenable`, `load_optimal_adjustment_set`. [LOAD](reference/CLAASSEN_DISCOVERY.md#local-optimal-adjustment) | A Boolean or the O-set, respectively. |
| Find an ordinary adjustment set | DAG, known ADMG, no-selection MAG, `CausalPAG`, or `CPDAG`. Supply interventions and outcomes. | `find_adjustment_set` or `find_minimum_cost_adjustment_set`. [Adjustment example](QUICKSTART.md#find-an-adjustment-set) · [Constrained search](reference/SEPARATOR_SEARCH.md) | Valid covariates, possibly empty. `AdjustmentNotFound` concerns this adjustment criterion and the supplied constraints. |
| Find front-door mediators | DAG. Supply treatments and outcomes, and optionally required and allowed mediators. | `find_frontdoor_adjustment_set`. [Front-door search](reference/FRONTDOOR_ADJUSTMENT.md) | The largest valid mediator set, possibly empty, or `None` if no set meets the constraints. |
| Find covariates for a conditional treatment effect | DAG, CPDAG, MPDAG, or `CausalPAG`. The fixed `conditioned_on` set must exclude possible descendants of treatment under the paper's path criterion. | `find_conditional_adjustment_set`. [Conditional adjustment](reference/CONDITIONAL_ADJUSTMENT.md) | Additional covariates to sum over and a conditional formula, or `ConditionalAdjustmentNotFound` for this adjustment criterion. |
| Find covariate blocks for sequential treatments | Known DAG or ADMG. Supply outcomes and a topological treatment order. | `find_minimal_sequential_adjustment`. [Sequential adjustment](reference/SEQUENTIAL_ADJUSTMENT.md) | Covariate blocks for the sequence, or `SequentialAdjustmentNotFound` for this treatment order. |
| Identify an intervention effect from observation | Known DAG or ADMG and query labels. The formula uses the observational joint. Use IDC when the query includes observed conditions. | `identify_causal_effect` (ID), `identify_conditional_causal_effect` (IDC), or `identify_causal_effect_with_pruning`. [ID and IDC](reference/PUBLISHED_IDENTIFICATION.md#known-dags-and-acyclic-directed-mixed-graphs) · [Pruning](reference/ID_PRUNING.md) | A formula or a nonidentification result. ID and pruned ID report a hedge for the input query. IDC reports one for its reduced joint. |
| Identify an effect using context-specific edge deletions | DAG including latent vertices, observed root controls with finite domains, and known edge deletions by control assignment. | `identify_context_specific_causal_effect`. [Root-control contexts](reference/PUBLISHED_IDENTIFICATION.md#identify-an-effect-by-root-control-context) | Formulas for each control assignment to weight by its observational probability, or a context where the separate check stopped. |
| Check global identifiability in a linear SEM | Known acyclic directed mixed graph. Directed edges allow coefficients, and bidirected edges allow error covariances. | `find_global_identifiability_obstruction`. [Global identifiability](reference/LINEAR_IDENTIFICATION.md#check-global-identifiability) | An induced-subgraph obstruction, or `None` when the covariance parametrization is injective. |
| Apply the half-trek criterion to a linear SEM | Known directed mixed graph, possibly with cycles. | `classify_half_trek`. [Half-trek criterion](reference/LINEAR_IDENTIFICATION.md#classify-a-graph-with-half-treks) | A generic identification order with half-trek paths, a generic infinite-to-one result with a cut, or an inconclusive result. |
| Identify an effect on whole clusters | `ClusterDAG` with a declared variable partition and cross-cluster edges. | `identify_cluster_causal_effect`. [C-DAG construction and ID](reference/CLUSTER_DAGS.md#construct-a-c-dag-and-identify-an-effect) | A formula over joint cluster values, or a hedge. |
| Simplify an observational ID formula | An `IdentifiedEffect` from ordinary ID. Equivalence holds on a strictly positive finite observational joint compatible with its graph. | `simplify_identification_formula`. [Formula simplification](reference/PUBLISHED_IDENTIFICATION.md#simplify-an-observational-id-formula) | A formula with eligible summations removed, or the original formula. |
| Identify an intervention effect from experiments | Known DAG or ADMG. Declare the targets for which complete hard-intervention kernels are available. The model has finite observed domains and a strictly positive full observational joint. | `identify_generalized_causal_effect` (gID) or `identify_conditional_generalized_causal_effect` (c-gID). [gID and c-gID](reference/PUBLISHED_IDENTIFICATION.md#known-dags-and-acyclic-directed-mixed-graphs) | A formula or a nonidentification result under the declared sources and model assumptions. c-gID records source hedges for the reduced joint query. |
| Identify a marginal effect for an equivalence class | `CausalPAG`, or `CPDAG`/`MPDAG` for a fully observed DAG model. All use the observational joint as the source. | `identify_pag_causal_effect` (IDP) or `identify_mpdag_causal_effect`. [Equivalence-class identification](reference/PUBLISHED_IDENTIFICATION.md#equivalence-classes) | A common observational formula or a graph-class nonidentification result. MPDAG identification returns a path witness on failure. |
| Identify a conditional effect for a PAG | No-selection `CausalPAG` and disjoint outcomes, interventions and evidence. | `identify_pag_conditional_effect` (CIDP). [Conditional PAG identification](reference/PUBLISHED_IDENTIFICATION.md#conditional-effects-in-a-pag) | An observational formula and exchange trace, or `UnresolvedConditionalPAGEffect` locating a blocked exchange or marginal IDP failure. |
| Check conditional invariance or a do-calculus rule for a PAG | A no-selection `CausalPAG` and the query's variable sets. | `check_pag_intervention_invariance` or `check_pag_do_calculus_rule`. [PAG reasoning](reference/PAG_REASONING.md) | The graphical verdict, with a connecting path if the criterion fails. |
| Recover a population distribution or effect from selected data | Known DAG or ADMG and a symbolic `Probability` for the complete joint at a fixed directed sink event. Ordinary recovery also accepts an unconditional joint declaration. External recovery takes an optional same-population margin declaration. | `recover_conditional_distribution`, `recover_causal_effect`, or `recover_causal_effect_with_external_data`. [Selection recovery](reference/PUBLISHED_IDENTIFICATION.md#selection-recovery) | A recovery formula when the chosen route succeeds. `RecoveryNotEstablished` and `ExternalRecoveryNotEstablished` leave recovery unresolved. |
| Recover a population odds ratio from selected data | Known DAG with a binary exposure–outcome arrow and a selection sink. Supply the covariate order and a supported stratum. | `recover_selection_odds_ratio`. [Odds-ratio recovery](reference/PUBLISHED_IDENTIFICATION.md#recover-an-odds-ratio) | A formula from four selected cells when the supplied order passes the sufficient criterion. |
| Recover a cell of the full law with missing data | Missingness DAG or ADMG, finite substantive state spaces and binary response states. | `nabi_full_law`. [Full-law formulas](reference/MISSING_DATA_FULL_LAW.md) | A formula for the joint cell or a colluding-path obstruction. |
| Check or enumerate m-adjustment sets | `MissingnessGraph` with substantive treatments and outcomes. | `m_adjustment_set_is_valid` or `iter_m_adjustment_sets`. [Missing-data adjustment](reference/MISSINGNESS.md#checking-m-adjustment-sets) | A verdict or the sets satisfying the graphical m-adjustment criterion. |
| Identify the effect on the treated | Known DAG or ADMG, a single treatment with factual and intervention values, and a finite outcome event. | `identify_effect_on_treated`. [Effect on the treated](reference/EFFECT_ON_TREATED.md) | Observational formula or graph-level bidirected-path obstruction. |
| Identify an outcome under selected causal paths | Known DAG or ADMG, selected proper paths and active and baseline treatment assignments. | `identify_path_specific_effect`. [Path-specific identification](reference/PATH_SPECIFIC_EFFECT.md) | Observational formula, recanting district, or ordinary ID hedge. |
| Identify a supported counterfactual event | Known DAG or ADMG, an explicit event, finite categorical state spaces for every vertex, and declared experiment sources. The identification route uses single-world reduction after logical simplification. | `identify_counterfactual` or `identify_conditional_counterfactual`. [Counterfactual identification](reference/PUBLISHED_IDENTIFICATION.md#counterfactuals) | An event formula or `UnresolvedCounterfactual` if the supported route fails. A conditional formula applies on positive evidence. A logically impossible conditioning event yields `UndefinedCounterfactualCondition`. |
| Find an experiment for a consistent counterfactual factor | Known DAG or ADMG, an already formed consistent factor's district, and ordered hard-intervention regimes. | `find_ctfidu_source`. [CTFIDU source selection](reference/CTFIDU_SOURCE.md) | First admissible source index and fixing sequence. `None` means the supplied regimes cannot reach the district. |
| Enumerate parent choices for IDA | `CPDAG` and treatment labels. | `ida_parent_sets`, `joint_ida_parent_sets`, or `joint_ida_parent_counts`. [IDA parent sets](reference/IDA.md) | Parent choices or their multiplicities. Effect computation also needs the population covariance for the corresponding linear model. |
| Find controls for an ancestral instrument | DAG, a direct treatment-to-outcome arrow, candidate instrument, and measured vertices. | `find_ancestral_instrument`. [Ancestral IV](reference/ANCESTRAL_IV.md) | A graphical instrument with its conditioning set, or `None` for this candidate. |
| Recover direct linear effects in a cyclic model | Exact target-to-passive experimental effects from declared regimes. | `solve_llc_direct_effects`. [Cyclic effect equations](reference/EXPERIMENTAL_DISCOVERY.md#design-experiments-and-recover-direct-effects) | The direct coefficients fixed by the equations and the unresolved coordinates. |

### Choose or compare experiments

| Task | Graph and inputs | Entry point | Result |
| --- | --- | --- | --- |
| Minimize the number of perfect experiments | Observational `CPDAG`. | `minimum_cpdag_intervention_targets`. [Fixed CPDAG design](reference/EXPERIMENTAL_DESIGN.md#designing-fixed-interventions-on-a-cpdag) | Target sets that distinguish every representative. |
| Minimize the cost of perfect experiments | Undirected chordal skeleton and optional vertex costs. | `find_minimum_cost_skeleton_design`. [Minimum-cost skeleton design](reference/EXPERIMENTAL_DESIGN.md#designing-minimum-cost-interventions-on-a-chordal-skeleton) | Target sets that separate every skeleton edge, with their exact additive cost. |
| Choose the next perfect experiment | Observational `CPDAG` and any known intervention cut directions. | `PerfectInterventionState` and `choose_singleton_intervention`. [Active causal discovery](reference/ACTIVE_DESIGN.md#choose-and-apply-the-next-perfect-experiment) | A singleton target chosen for the specified graph objective. |
| Maximize guaranteed orientations within a budget | Connected undirected `CPDAG`, total budget, and optional singleton costs. | `find_budgeted_singleton_design`. [LazyIter batch design](reference/ACTIVE_DESIGN.md#plan-a-cost-constrained-singleton-batch) | A fixed batch of separate singleton experiments, its cost, and the number of orientations guaranteed across outcomes. |
| Learn the graph of a fully observed system with possible cycles | Undirected supergraph of the true skeleton and regime-specific CI answers from full-support randomized hard interventions. | `plan_colored_interventions`, `learn_cyclic_reachability`, `plan_lifted_interventions`, and `learn_cyclic_graph`. [Two-stage cyclic discovery](reference/INTERVENTION_ALGORITHMS.md#learn-a-cyclic-graph-in-two-stages) | A first batch to learn reachability and strongly connected components, and a second batch to recover the directed graph. |
| Verify a candidate DAG by intervention | DAG, with optional costs, prior targets, or edges to verify. | `find_minimum_atomic_verifying_set`. [DAG verification](reference/ACTIVE_DESIGN.md#verify-a-candidate-dag) | A minimum-cost set of separate singleton experiments. |
| Choose experiments to identify an effect | DAG or ADMG, query vertices, and optional allowed targets and costs. | `find_minimum_cost_effect_design`. [Effect design](reference/INTERVENTION_ALGORITHMS.md#experiments-for-an-effect-or-response) | A least-cost design and its gID formula, or `None` within the allowed targets. |
| Refine a PAG using response-only experiments | Closed PAG, observed response label, and exact feedback for each chosen treatment. | `run_response_only_acic`. [Response-only ACIC](reference/INTERVENTION_ALGORITHMS.md#response-only-acic-with-exact-feedback) | Common marks and pure arrows, experiment trace, and remaining treatments. |
| Check a candidate across overlapping experiments | DAG or ADMG and target sets paired with MAGs of their measured variables. | `find_hard_intervention_regime_mismatches`. [Comparing regimes](reference/INTERVENTION_ALGORITHMS.md#compare-and-combine-intervention-regimes) | The regimes whose supplied MAG disagrees with the candidate. |
| Rank PAG experiments by local marks | `ClosedPAG`, optional endpoint facts, and ideal feedback revealing the marks at the target. | `rank_mag_local_interventions`. [MAG experiment ranking](reference/ACTIVE_DESIGN.md#rank-experiments-by-local-mag-marks) | Exact outcome counts and the corresponding entropy ranking. |

### More graph and identification references

- **Equivalence classes.** [Count or sample DAGs](reference/CPDAG_SAMPLING.md), [iterate DAG extensions](reference/DAG_ENUMERATION.md), or [construct an interventional essential graph](reference/INTERVENTIONAL_ESSENTIAL_GRAPHS.md).
- **Mixed graphs.** [Convert an ADMG to a MAG](reference/ADMG_TO_MAG.md), [enumerate MAGs](reference/MAG_ENUMERATION.md), or use [PAG views](reference/GRAPH_OPERATIONS.md#pag-views-and-orientation) and [FCI orientation from separating sets](reference/FCI_ORIENTATION.md).
- **Graph structure and implications.** [ADMG head–tail partition and ordered-local CI](reference/ADMG_MARKOV.md), [observational equality constraints](reference/TIAN_CONSTRAINTS.md), [chordal elimination orders and forests](reference/CHORDAL.md), and [trek separation in linear DAG models](reference/TREK_SEPARATION.md).
- **Interventions and counterfactuals.** [Soft-intervention equivalence](reference/SOFT_INTERVENTION.md), [district-kernel and proxy experiment design](reference/EXPERIMENTAL_DESIGN.md), [identification](reference/PUBLISHED_IDENTIFICATION.md) including [recanting districts](reference/PUBLISHED_IDENTIFICATION.md#recanting-districts), [SWIGs](reference/SWIG.md), and [counterfactual calculus](reference/COUNTERFACTUAL_CALCULUS.md).
- **Other references.** [Recovery and testability with missing data](reference/MISSINGNESS.md) and the [C11 API](native.md).

For efficient adjustment, see the [DAG O-set](reference/DAG_ADJUSTMENT.md) for
a fully observed linear causal model, [Smucler et al.](reference/SMUCLER_ADJUSTMENT.md)
for a known DAG with a specified observed subset, or
[Runge](reference/RUNGE_ADJUSTMENT.md) for a known ADMG with an optional fixed
conditioning set. For the role of `conditioned_on` in identification, see
[IDC](reference/PUBLISHED_IDENTIFICATION.md#known-dags-and-acyclic-directed-mixed-graphs).
With an exact conditional independence oracle and no supplied graph, see the
[LSAS rules](reference/LSAS_SELECTION.md).

For gID, c-gID, and CTFIDU source selection, `experiment_interventions=[()]`
declares observation and `experiment_interventions=[]` declares no source.
[gID and c-gID](reference/PUBLISHED_IDENTIFICATION.md#known-dags-and-acyclic-directed-mixed-graphs)
deduplicate targets and order them canonically.
[CTFIDU source selection](reference/CTFIDU_SOURCE.md) uses the supplied regime
order, and its `source_index` refers to the original sequence.

For heterogeneous source distributions, deterministic mechanisms, systematic
selection, periodic time graphs, and other graph-based identification
extensions, see [data fusion and identification](reference/DATA_FUSION.md).

## Estimate an effect from data

Given valid front-door mediators, use the [plug-in mean estimator](reference/FRONTDOOR_ESTIMATION.md)
for categorical treatment and mediators and a numeric outcome. For a single
instrument, see the [graphical condition, binary bounds, and 2SLS example](reference/IV_ESTIMATION.md).
For treatment- and outcome-inducing proxies, see [finite bridge estimation](reference/PROXIMAL_ESTIMATION.md).
The [DML example](reference/DML_ESTIMATION.md) uses DoubleML to estimate an effect
under observed adjustment.

For a selection of dated implementation reviews and their paper editions, see the [paper review history](reference/PAPER_REVIEWS.md).

## Read the result

Use the documented result type to tell success from failure. A successful
adjustment or separator may contain an empty vertex set. When a result
records a reason, hedge, or path, use that detail to interpret the
decision under the operation's assumptions.

Malformed inputs raise domain or validation exceptions. A search limit,
such as `SearchBudgetExceeded` or `ConditionalGeneralizedBudgetExceeded`,
means the operation could not finish within that budget. For a lazy
search, results yielded before the exception are valid individually.
Normal exhaustion is needed to claim a complete enumeration.
