# Data fusion and identification extensions

Use a validated `DAG` or `AcyclicDirectedBidirectedGraph` for the
graph operations. `Probability(A, C, B)` denotes a kernel with
outcomes `A`, conditioning variables `C`, and actions `B`.
[Lean results and source versions](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/cga.md#data-fusion-and-identification-extensions)

## Multiple sources

`plan_ancestral_source_pruning` checks Tabell et al.'s Theorem 7 input
condition. When it passes, the plan supplies the reduced graph, the
restricted unconditional query, and a marginalization formula for each
retained source. When an input action or observation falls outside the
proper ancestors of the query's outcomes, `blocking_roles` names the
source and vertex and the plan preserves all inputs.

```python
from causal_graph_algorithms import DAG, Probability, plan_ancestral_source_pruning

graph = DAG.from_text("X -> Y\nX -> Z\nY -> Z")
query = Probability("Y", interventions="X")
sources = (Probability("Z"), Probability(("X", "Y"), "Z"))
assert plan_ancestral_source_pruning(graph, query, sources).blocking_roles == ((1, "Z"),)
```

`check_kernel_derivation` replays do-search rules 1−, 2+, 4, 5 and
6+. A `DerivationStep` references a zero-based source index or a
previously derived kernel at the next available index. Each source
must describe a compatible regime of the same declared graph. The
result gives a symbolic formula and the context values outside the
query needed to evaluate it. Evaluate only on cells where the source
conditionals and the formula's denominators are supported.

## Other identification operations

| Task | Operation and assumptions |
| --- | --- |
| Declared deterministic mechanisms | `functional_conditioning_closure` adds vertices determined by conditioned parents. `functional_latent_projection` eliminates declared hidden functional vertices before ordinary projection. `identify_effect_with_hidden_functional_variables` then calls ordinary ID under the positive observed-law assumption of Chen–Darwiche Corollary 14. |
| Systematic selection | `context_selected_g_formula` evaluates the fully observed finite formula with supplied mechanisms' laidback statuses, parent support, and joint cells. |
| Periodic causal graph | `periodic_admg_segment` creates a finite segment from periodic lagged edge templates. To query that segment, use ordinary ID on the returned ADMG. |
| Stochastic policy exchange | `stochastic_rule_two_checks` returns the separation checks in the two supplied policy graphs. |
| Signed monotonicity | `reduce_monotone_binary_pair` simplifies the joint event for an ordered pair of binary potential responses under the supplied monotonicity assumption. |
| Linear instrumental cutsets | `check_instrumental_cutset` checks the no-known-coefficient version of the flow premises. `instrumental_cutset_minor_ratio` evaluates the exact determinant ratio from supplied covariance columns. |
