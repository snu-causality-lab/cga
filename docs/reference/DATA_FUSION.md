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


## Review history

The implementation reviews below cover CGA commit
`87f4ba4ea5e40666d84f34d28ff0b50c248b1423`. The edition links lead to the
OCS source checks and reviewed PDF identities. The regression links show
the corresponding code-level scope.

| Paper | Reviewed | Checked edition | Implementation scope | Model ID | Effort | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Tabell et al. | 2026-12-18 | [JMLR 27(175)](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/tabell-et-al-2026-clustering-and-pruning.md#review-history) | Ancestral pruning guard and input marginalization. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_data_fusion.py) |
| Tikka et al. | 2026-12-18 | [JSS 99(5)](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/tikka-et-al-2021-do-search.md#review-history) | Rules 1−, 2+, 4, 5, 6+ and the Figure 8 formula. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_data_fusion.py) |
| Chen–Darwiche | 2026-12-18 | [NeurIPS 2024 proceedings](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/chen-darwiche-2024-functional-dependencies.md#review-history) | Deterministic closure, functional projection and Figures 2–4. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_functional_dependencies.py) |
| Lee et al. | 2026-12-18 | [UAI 2024 proceedings](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/lee-ghassami-shpitser-2024-systematic-selection.md#review-history) | Fully observed Eq. (2) and missing parent support. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_context_selected_g_formula.py) |
| Jahn et al. | 2026-12-18 | [CLeaR 2025 proceedings](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/jahn-karnik-schulman-2025-causal-time-series-identification.md#review-history) | Periodic segment construction and Figure 3 cut comparison. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_periodic_causal_graph.py) |
| Correa–Bareinboim | 2026-12-18 | [AAAI 2020 proceedings](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/correa-bareinboim-2020-stochastic-interventions.md#review-history) | Rule 2 separation in both regimes and Figure 3. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_stochastic_rule_two.py) |
| Maiti et al. | 2026-12-18 | [AAAI 2025 proceedings](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/maiti-et-al-2025-monotonicity-counterfactuals.md#review-history) | Lemma 2 binary event reduction. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_monotone_counterfactual.py) |
| Kumor et al. | 2026-12-18 | [NeurIPS 2019 main paper and supplement](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/kumor-et-al-2019-instrumental-cutsets.md#review-history) | Figure 2(b) cutset check without known coefficients and the determinant ratio. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_instrumental_cutsets.py) |
