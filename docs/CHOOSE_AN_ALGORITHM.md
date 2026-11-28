# Choose an algorithm

Start with the query, the graph you have, and the distributions available
for that query. Identification and recovery return symbolic formulas whose
probability terms name the required sources.
[Full algorithm catalog](../README.md#algorithms-and-references)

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

| Task | Graph and inputs | Entry point | Result |
| --- | --- | --- | --- |
| Test graphical separation | `DAG` for d-separation. DAG, ADMG, `AncestralGraph`, or MAG for m-separation. Supply endpoints and the conditioning set. | `d_separated_sets`, `m_separated_sets`. [CI and oracles](reference/GRAPH_OPERATIONS.md#ci-values-oracles-and-graphoid-deductions) | Boolean separation for the supplied query. |
| Find a separator with eligibility constraints | DAG, ADMG, `AncestralGraph`, or MAG. Supply endpoints and any required or allowed vertices. | `find_m_separator`, `find_minimal_m_separator`, or `find_minimum_cost_m_separator`. [Separator search](reference/SEPARATOR_SEARCH.md) | A separator satisfying the constraints, or `SeparatorNotFound` when no separator exists within them. |
| Find an ordinary adjustment set | DAG, known ADMG, no-selection MAG, `CausalPAG`, or `CPDAG`. Supply interventions and outcomes. | `find_adjustment_set` or `find_minimum_cost_adjustment_set`. [Adjustment example](QUICKSTART.md) · [Constrained search](reference/SEPARATOR_SEARCH.md) | Valid covariates, possibly empty. `AdjustmentNotFound` concerns this adjustment criterion and the supplied constraints. |
| Find a conditional or sequential adjustment | For conditional adjustment, DAG, CPDAG, MPDAG, or `CausalPAG`. Conditioning must exclude possible descendants of treatment. For sequential adjustment, known DAG or ADMG and a topological treatment order. | `find_conditional_adjustment_set` or `find_minimal_sequential_adjustment`. [Conditional adjustment](reference/CONDITIONAL_ADJUSTMENT.md) · [Sequential adjustment](reference/SEQUENTIAL_ADJUSTMENT.md) | Covariates for the conditional formula or a sequence of adjustment blocks. The corresponding `*NotFound` result concerns that formula class. |
| Identify an intervention effect from observation | Known DAG or ADMG and the observational joint. Use the conditional variant when the query includes observed conditions. | `identify_causal_effect` (ID) or `identify_conditional_causal_effect` (IDC). [ID and IDC](reference/PUBLISHED_IDENTIFICATION.md#known-dags-and-acyclic-directed-mixed-graphs) | A formula or a nonidentification result with a hedge. IDC records the hedge for the reduced joint query. |
| Identify an intervention effect from experiments | Known DAG or ADMG and complete hard-intervention kernels. The model has finite observed domains and a strictly positive full observational joint. | `identify_generalized_causal_effect` (gID) or `identify_conditional_generalized_causal_effect` (c-gID). [gID and c-gID](reference/PUBLISHED_IDENTIFICATION.md#known-dags-and-acyclic-directed-mixed-graphs) | A formula or a nonidentification result under the supplied sources and model assumptions. c-gID records source hedges for the reduced joint query. |
| Identify a marginal effect for an equivalence class | `CausalPAG` with an observational joint, or `CPDAG`/`MPDAG` for a fully observed DAG model with an observational joint. | `identify_pag_causal_effect` (IDP) or `identify_mpdag_causal_effect`. [Equivalence-class identification](reference/PUBLISHED_IDENTIFICATION.md#equivalence-classes) | A common observational formula or a graph-class nonidentification result. MPDAG identification returns a path witness on failure. |
| Recover a population distribution or effect from selected data | Known DAG or ADMG and a complete selected joint at a fixed directed sink event. The ordinary recovery functions also accept an unconditional joint. External recovery accepts an optional same-population joint margin with the selected joint. | `recover_conditional_distribution`, `recover_causal_effect`, or `recover_causal_effect_with_external_data`. [Selection recovery](reference/PUBLISHED_IDENTIFICATION.md#selection-recovery) | A recovery formula when the chosen route succeeds. `RecoveryNotEstablished` and `ExternalRecoveryNotEstablished` leave recovery unresolved. |
| Identify a supported counterfactual event | Known DAG or ADMG, an explicit event, finite categorical state spaces for every vertex, and declared experiment sources. The identification route uses single-world reduction after logical simplification. | `identify_counterfactual` or `identify_conditional_counterfactual`. [Counterfactual identification](reference/PUBLISHED_IDENTIFICATION.md#counterfactuals) | An event formula or `UnresolvedCounterfactual` if the supported route fails. A conditional formula applies on positive evidence. A logically impossible conditioning event yields `UndefinedCounterfactualCondition`. |
| Find an experiment for a consistent counterfactual factor | Known DAG or ADMG, an already formed consistent factor's district, and ordered hard-intervention regimes. | `find_ctfidu_source`. [CTFIDU source selection](reference/CTFIDU_SOURCE.md) | First admissible source index and fixing sequence. `None` means the supplied regimes cannot reach the district. |
| Enumerate parent choices for IDA | `CPDAG` and treatment labels. | `ida_parent_sets`, `joint_ida_parent_sets`, or `joint_ida_parent_counts`. [IDA parent sets](reference/IDA.md) | Parent choices or their multiplicities. Effect computation also needs the population covariance for the corresponding linear model. |

For gID, c-gID, and CTFIDU source selection, `experiment_interventions=[()]`
declares observation and `experiment_interventions=[]` supplies no source.
gID and c-gID deduplicate targets and put them in canonical order.
`find_ctfidu_source` preserves supplied regime order and selects the
first admissible regime. Its `source_index` refers to the original
sequence.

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
