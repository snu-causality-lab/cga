# Identification, fixing, and selection recovery

Identification and recovery construct symbolic expressions from graphs and
declared data sources. `Probability` leaves name terms from observational,
intervention, or selected distributions. `Product`, `Summation`, and `Ratio`
combine them. Use `probability_expression_to_tex(result.formula)` for these
formulas and `value_expression_to_tex(result.formula)` for counterfactual
event formulas. The caller supplies the distributions, support, and causal
assumptions needed to evaluate a formula.

## Known DAGs and acyclic directed mixed graphs

These functions accept `DAG` and `AcyclicDirectedBidirectedGraph`, including
ADMGs with bows.

| Operation | Query and source | Basis |
| --- | --- | --- |
| `identify_causal_effect` | `P(Y \| do(X))` from the observed joint | [Shpitser and Pearl, AAAI 2006](https://aaai.org/Papers/AAAI/2006/AAAI06-191.pdf), [Shpitser, 2023](https://arxiv.org/abs/2307.03750) |
| `identify_conditional_causal_effect` | `P(Y \| do(X), Z)` from the observed joint | [Shpitser and Pearl, UAI 2006](https://escholarship.org/uc/item/4s66k31k) |
| `identify_generalized_causal_effect` | `P(Y \| do(X))` from complete hard-experiment kernels | [Kivva et al., UAI 2022](https://proceedings.mlr.press/v180/kivva22a.html) |
| `identify_conditional_generalized_causal_effect` | `P(Y \| do(X), Z)` from complete hard-experiment kernels | [Kivva, Etesami, and Kiyavash, UAI 2023](https://proceedings.mlr.press/v216/kivva23a.html) |

ID applies the intrinsic-district test to the full requested effect before
constructing a formula. A nonidentified strict subquery alone cannot establish
the result for the full query. The tests include the [exact-query hedge
example](../../tests/fixtures/papers/shpitser_2023_figure1c_hedge_counterexample.json).
IDC treats `conditioned_on` as query evidence. Rule 2 allows some evidence
vertices to move into the intervention set. Any returned hedge concerns the
reduced joint query. [Covariate adjustment for a conditional effect](CONDITIONAL_ADJUSTMENT.md)
keeps the supplied conditioning set fixed and sums over additional covariates.

For gID and c-gID, each entry in `experiment_interventions` declares a full
kernel over the other vertices at every assignment of that target. For example,
`((), ("X",))` declares the observational joint and the kernel for intervening
on `X`. An empty collection declares no source. Both routines deduplicate
targets and order them by target size, then by graph vertex order. They assume
finite observed domains, compatible sources, and a strictly positive
observational joint even when observation is unavailable as a source.

c-gID applies Rule 2 to each conditioning vertex `z`. It removes edges
with arrowheads at `X` and directed edges out of `z`, then tests whether
`{z}` and `Y` are m-separated given `X` and the other conditioning
vertices. The printed MaxBI line 5 uses a different cut. In the graph
`X → Z → Y, X ↔ Z`, that cut misses the exchange of `Z`. Two strictly
positive models agree on the observational joint but give different
`P(Z = 1 | do(X = 0))`, $7/16$ and $5/16$. In both, the requested
`P(Y | do(X), Z)` is identified as `P(Y | Z)`. c-gID runs gID on the
reduced joint query and returns any
nonidentification witness for that query. If `max_rule_two_checks` prevents
completion, it raises `ConditionalGeneralizedBudgetExceeded`.
[Positive binary regression](../../tests/python/test_conditional_generalized_identification.py) ·
[MaxBI and Figure 2 source fixture](../../tests/fixtures/papers/kivva_2023_cgid.json)

```python
from causal_graph_algorithms import DAG, IdentifiedEffect, identify_causal_effect

graph = DAG.from_text("Z --> X; Z --> Y; X --> Y")
result = identify_causal_effect(graph, outcomes="Y", interventions="X")
assert isinstance(result, IdentifiedEffect)
```

### Simplify an observational ID formula

Call `simplify_identification_formula` with an `IdentifiedEffect` from
ordinary ID. The returned expression is equal to the original for any
strictly positive finite observational joint compatible with the result's DAG
or ADMG. Simplification is optional and leaves the original ID result intact.

Figure 3 of Tikka and Karvanen (2017) simplifies the ID expression
\(\sum_{y,z}P(y)P(z\mid y)P(x\mid y,z,w)\) to
\(\sum_z P(z)P(x\mid z,w)\). The graph entails \(Y\perp W\mid Z\).
[Paper §5](https://www.jmlr.org/papers/volume18/16-166/16-166.pdf#page=14)

```python
from causal_graph_algorithms import (
    DAG,
    IdentifiedEffect,
    Probability,
    Product,
    Summation,
    identify_causal_effect,
    simplify_identification_formula,
)

edges = "Y --> Z; Y --> X; Z --> W; Z --> X; W --> X"
result = identify_causal_effect(DAG.from_text(edges), outcomes="X", interventions="W")
assert isinstance(result, IdentifiedEffect)
expected = Summation("Z", Product((Probability("Z"), Probability("X", ("Z", "W")))))
assert simplify_identification_formula(result) == expected

changed = DAG.from_text(edges + "; Y --> W")
changed_result = identify_causal_effect(changed, outcomes="X", interventions="W")
assert isinstance(changed_result, IdentifiedEffect)
assert simplify_identification_formula(changed_result) is changed_result.formula
```

The pass considers sums of ordinary probability factors. To remove a bound
variable \(Y\), it starts with the unique factor \(P(Y\mid C)\). At a factor
\(P(A\mid Y,D)\), it aligns the conditioning sets by checking
\(Y\perp C\mathbin{\triangle}D\mid C\cap D\) when \(C\ne D\). The chain rule
then emits \(P(A\mid D)\) and carries forward \(P(Y\mid A,D)\). Summing this
last conditional over \(Y\) contributes one. A rewrite applies only when
every factor involving \(Y\) can be processed and every other variable in
the body remains present. The pass visits affected factors in the graph's
directed topological order and retains their relative order in the output.
Exact rational SCM tests evaluate both expressions
against the intervention in the paper example and check the graph with
\(Y\to W\).

The pass covers this restricted chain-rule transformation. The paper's
general simplification-set search and quotient cancellation are beyond
this API's scope.

## Identify an effect by root-control context

`identify_context_specific_causal_effect` implements the sufficient procedure from Algorithm 1 of Mokhtarian et al. Supply a DAG including latent vertices, its observed subset, the full finite domain of each observed root control, and the context-specific edge deletions. A deletion says that the child's structural function omits that parent in the specified context. The label key is a tuple of values in `control_domains` order. An edge deletion applies whenever the child's control parents agree with its label. CGA then projects each reduced graph onto its observed non-control vertices and runs ID. [AISTATS 2022, Definitions 2, 5–6 and Algorithm 1](https://proceedings.mlr.press/v151/mokhtarian22a.html)

```python
from causal_graph_algorithms import DAG, ContextSpecificEffect, identify_context_specific_causal_effect

# Figure 4. U is latent, and the mechanism changes with the observed root C.
graph = DAG.from_text("U --> X --> Y; U --> Y; C --> X; C --> Y")
result = identify_context_specific_causal_effect(
    graph,
    observed=("C", "X", "Y"),
    control_domains={"C": (0, 1)},
    edge_labels={(0,): (("U", "X"),), (1,): (("X", "Y"),)},
    interventions="X",
    outcomes="Y",
)
assert isinstance(result, ContextSpecificEffect)
assert tuple(branch.assignment for branch in result.branches) == ((("C", 0),), (("C", 1),))
```

Each branch holds a probability expression with the control values fixed. For a strictly positive observational joint, evaluate each expression and weight it by the observational probability of its assignment. For Figure 4 the branches reduce to `P(Y | X, C=0)` and `P(Y | C=1)`. If separate ID encounters a hedge, `ContextSpecificIdentificationNotEstablished` identifies the context and its hedge. The full labelled graph can still identify the effect through mechanisms shared across contexts, as in the OCS counterexample to the necessity direction of Theorem 1. [Paper examples and counterexample regressions](../../tests/python/test_context_specific_identification.py) · [OCS proof and counterexample](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/mokhtarian-et-al-2022-control-variable-csi.md)

## Recanting districts

`find_recanting_district` checks Definition 2 of Shpitser (2013) on a `DAG` or
an `AcyclicDirectedBidirectedGraph`, including ADMGs with bows. It removes the
treatments, keeps the outcomes and their directed ancestors in the remaining
graph, and finds the components connected by bidirected edges in the induced
graph.
A recanting district contains the first successors of a selected path and an
excluded path from the same treatment. The successors may be the same vertex.
[Shpitser, 2013](https://doi.org/10.1111/cogs.12058), [Definition 2 in the author preprint](https://arxiv.org/pdf/1205.0241#page=28)

The `interventions` and `outcomes` arguments each take a vertex label or a nonempty
iterable of labels. They must name disjoint sets of known vertices.
Supply an iterable of ordered vertex-label sequences as `selected_paths`.
A proper path follows one or more directed edges from a treatment to an
outcome and encounters treatment only at its start. It may pass through one
outcome on its way to another. Every proper path absent from the supplied set
is excluded. An empty selection and repeated copies of a path are allowed.

The function returns one deterministic `RecantingDistrictWitness` or `None`
if no district meets Definition 2. The witness contains the treatment,
district vertices in graph order, and both paths. Here the paths share the
edge from `A` to `M`.

```python
from causal_graph_algorithms import DAG, find_recanting_district

graph = DAG.from_text("A --> M --> Y; M --> L --> Y")
witness = find_recanting_district(
    graph,
    interventions="A",
    outcomes="Y",
    selected_paths=[("A", "M", "Y")],
)
assert witness is not None
assert witness.treatment == "A"
assert witness.district == ("M",)
assert witness.selected_path == ("A", "M", "Y")
assert witness.excluded_path == ("A", "M", "L", "Y")
```

Open Causal Science proves equivalence to Definition 2 for its finite ADMG
checker and checks Figures 4 and 5 in Lean. [OCS paper record](https://github.com/snu-causality-lab/open-causal-science/blob/51af06a9f7e0691cbfcc7e9fee8f81c0be8d6f29/docs/papers/shpitser-2013-longitudinal-mediation.md)

## Equivalence classes

- `identify_pag_causal_effect` implements the marginal IDP procedure for
  `P(Y | do(X))` in a no-selection `CausalPAG`, using the possible-descendant
  criterion in Proposition 2. The full May 2022 R-86 gives this procedure as
  Algorithm 1 and presents conditional PAG identification separately as CIDP
  in Algorithm 2. `NonIdentifiedPAGEffect` reports graph-class nonidentification.
  Its `terminal_target_vertices` and `terminal_kernel_vertices` identify the
  terminal IDP subproblem.
  [Jaber, Ribeiro, Zhang, and Bareinboim, R-86](https://causalai.net/r86.pdf#page=7)
- `identify_mpdag_causal_effect` accepts `DAG`, `CPDAG`, and `MPDAG` in the
  fully observed DAG model. It returns a factorization over undirected
  components (MPDAG buckets) or a `NonIdentifiedMPDAGEffect` with a proper
  possibly causal path starting with an undirected edge. Its
  [path criterion](GRAPH_OPERATIONS.md#ancestry-and-possible-paths) checks
  backward arrowheads on chords. `enumerate_mpdag_effects` uses the same graph
  views for the IDGraphs split into subclasses that each identify the effect.
  [Perković, UAI 2020](https://proceedings.mlr.press/v124/perkovic20a.html),
  [Guo and Perković, AISTATS 2021](https://proceedings.mlr.press/v130/guo21c.html)

In a fixed causal diagram, a district, or c-component, is a bidirected-connected
set maximal under inclusion. In the R-86 PAG procedure, buckets are components
of circle–circle edges in the current induced graph. The pc-relation joins
distinct vertices when there is a collider path with no visible edge and can
fail transitivity. The search uses the input PAG's visibility labels throughout.
OCS checks Example 3 and proves the quotient step under stated kernel and
support premises.
[Representative districts](https://github.com/snu-causality-lab/open-causal-science/blob/63e4c1d35786a5fd9496931bf796dfdec035c19d/docs/papers/jaber-zhang-bareinboim-2019-idp.md) · [R-86 proof companion](https://github.com/snu-causality-lab/open-causal-science/blob/63e4c1d35786a5fd9496931bf796dfdec035c19d/docs/papers/jaber-et-al-2022-marginal-idp.md#proposition-2s-bucket-quotient)

### Conditional effects in a PAG

`identify_pag_conditional_effect` accepts a no-selection `CausalPAG` and three disjoint sets. CIDP moves treatment or evidence vertices together by circle bucket. Each Rule 2 test uses the original graph's visibility, cuts arrowheads into the other interventions, and deletes visible outgoing edges or changes invisible outgoing edges to bidirected ones at the moved vertices. When all definite-status connecting paths are blocked, it records the exchange. It then applies IDP to the reduced joint and normalizes over the outcomes on the query support. [Jaber et al., Definition 2](https://causalai.net/r86.pdf#page=4) · [Definition 3 and Theorem 1](https://causalai.net/r86.pdf#page=5) · [Algorithm 2](https://causalai.net/r86.pdf#page=8)

```python
from causal_graph_algorithms import (
    CausalPAG, EndpointMarkedGraph, IdentifiedConditionalPAGEffect,
    MaximalAncestralGraph, identify_pag_conditional_effect,
)

# A directed representative of the PAG in R-86 Figure 5(a).
seed = EndpointMarkedGraph.from_text(
    "A -> B; B -> E; B -> F; C -> E; F -> E; G -> E; G -> F; B -> Y; E -> Y; F -> Y"
)
pag = CausalPAG.from_mag(MaximalAncestralGraph.from_graph(seed))
result = identify_pag_conditional_effect(pag, outcomes="Y", interventions=("A", "F"), conditioned_on=("B", "E"))
assert isinstance(result, IdentifiedConditionalPAGEffect)
assert [(step.variables, step.direction) for step in result.exchanges] == [
    (("A",), "action_to_observation"), (("E",), "observation_to_action"),
]
```

On Figure 5 the regression evaluates the resulting formula on an exact finite SCM and compares it with the original conditional effect and the paper's simplified `P(Y | B, E, F)`. In the final exchange test the baseline actions are `{E, F}` and lower manipulation turns the invisible `B → Y` into `B ↔ Y`, blocking the exchange of `{A, B}`. The NeurIPS proceedings give this edge. The May R-86 prose gives `B ↔ E` and omits `F` in its description of that test. [NeurIPS proceedings, Example 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/17a9ab4190289f0e1504bbb98d1d111a-Paper-Conference.pdf#page=9) · [May R-86, Example 4](https://causalai.net/r86.pdf#page=9) · [Regression](../../tests/python/test_pag_conditional_identification.py)

`UnresolvedConditionalPAGEffect` records the first blocked action exchange, with its path, or the terminal marginal IDP failure. Those results describe where the algorithm stopped. OCS checks particular reduced-joint witnesses and records open steps in the general argument that uses R-86 Theorem 5. With empty evidence, the function uses marginal IDP directly. `max_path_extensions` bounds the simple-path search across Rule 2 tests. Exceeding it raises `SearchBudgetExceeded`. [OCS, Appendix E review](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/jaber-et-al-2022-marginal-idp.md#appendix-e-and-exact-reduced-joints)

## Conditional ADMGs and Tian adjustment

`CADMG` stores random and fixed vertices. `fixable_vertices`,
`fixing_sequence_is_valid`, `fix_vertices`, and `find_fixing_sequence` implement
graph fixing and reachability. `intrinsic_set_is_valid` tests one set and
`intrinsic_sets` enumerates the intrinsic sets. `CADMGKernel` and `fix_kernel`
implement symbolic kernel fixing. The positive nested-Markov premise supplies
the normalization and fixing-order guarantees. A bound on the number of
reachable states is available for enumeration. [Richardson, Evans, Robins,
and Shpitser, 2023](https://doi.org/10.1214/22-AOS2253)

`tian_adjustment_to_uca` provides the singleton Tian sufficient construction and
groups chain factors into consecutive blocks. The supplied topological order
contains every vertex and ends with the outcome. The result describes the
identification expression and its factors. [Jung, Tian, and Bareinboim, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/0c4bc137edaf0eb7f66a87275a8be706-Paper-Conference.pdf)

## Selection recovery

Use a known DAG or ADMG and a `Probability` for the complete selected joint.
Its `conditioned_on` names the selection sink and `conditioned_values` gives
the fixed selection value. The other vertices are the variables of that joint.
The selected distribution is the input data source. Conditional-effect query
evidence is supplied separately. Declare any same-population margin as an
unconditional `Probability` over a subset of those variables. The caller
supplies compatible distributions and support for the ratios in the formulas.

- `recover_conditional_distribution` implements the conditional recovery
  criterion. It can also read a conditional distribution from an unconditional
  joint.
  [Bareinboim, Tian, and Pearl, 2014](https://ftp.cs.ucla.edu/pub/stat_ser/r425.pdf)
- `selection_adjustment_pair_is_valid`, `find_selection_adjustment_pair`, and
  `iter_selection_adjustment_pairs` use constructive adjustment pairs with
  selected data and an optional same-population margin.
  [Correa, Tian, and Bareinboim, 2018](https://causalai.net/r29.pdf)
- `recover_causal_effect` performs selected-only RC. When the declared input is
  unconditional it uses ordinary ID. Both recovery calls return
  `RecoveredDistribution` on success or `RecoveryNotEstablished` when their
  route leaves recovery unresolved. In the six-vertex regression, RC stops
  and a selected-only adjustment pair still gives a recovery formula.
  [Regression fixture](../../tests/fixtures/papers/correa_tian_bareinboim_2019_rc.json) ·
  [Bareinboim and Tian, 2015](https://ftp.cs.ucla.edu/pub/stat_ser/r445.pdf),
  [Correa, Tian, and Bareinboim, 2019](https://causalai.net/r38.pdf)
- `recover_causal_effect_with_external_data` uses IDSB/RCE and accepts
  an optional population margin. It requires selected data and returns
  `RecoveredExternalEffect` with a formula or `ExternalRecoveryNotEstablished`.
  [Correa, Tian, and Bareinboim, 2019](https://causalai.net/r38.pdf)

With the external margin `P(C)` in the seven-vertex regression,
generalized adjustment with `({W, A, C}, {C})` recovers the effect in a
strictly positive finite model while IDSB stops. The paper’s Figure 2(b)
has the reverse outcome. [Lean graph and source comparison](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/correa-tian-bareinboim-2019-selection-identification.md#when-generalized-adjustment-uses-an-external-margin) ·
[Regression](../../tests/python/test_external_selection_recovery.py)

`RecoveryBudgetExceeded` reports resource exhaustion. `NoSelectionAdjustmentPair`
means the criterion admits no adjustment pair within the supplied constraints.

### Recover an odds ratio

`recover_selection_odds_ratio` returns a value-aware formula for the
population odds ratio when a supplied covariate order passes Equation (1).
Give a fully observed, population-Markov DAG containing the exposure-to-outcome
arrow and a selection sink. Exposure and outcome are binary, and the
paper's baseline conditioning set $C$ is empty. Supply the ordered
covariates and their fixed values as `stratum`.

```python
from causal_graph_algorithms import DAG, DirectedBidirectedGraph, recover_selection_odds_ratio

graph = DAG.from_graph(DirectedBidirectedGraph(
    nodes=("X", "Y", "W", "S"),
    directed=(("X", "Y"), ("X", "S"), ("Y", "W"), ("W", "S")),
))
formula = recover_selection_odds_ratio(
    graph, exposure="X", outcome="Y", selection="S", stratum=(("W", "0"),),
)
assert formula is not None
```

For Figure 2 this formula is $p_{00}p_{11}/(p_{01}p_{10})$, where the
four positive cells are conditional on $W=0,S=1$. Set `exposure_values`,
`outcome_values`, or `selection_value` to override the default binary
labels. `None` leaves recovery unresolved for the supplied order. The
operation checks that order with the sufficient direction of Theorem 4.
[Chen and Pearl (2013), Figure 2 and Theorem 4](https://proceedings.mlr.press/v31/chen13b.pdf) ·
[OCS paper companion](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/chen-pearl-2013-selection-bias-odds-ratio.md)

## Counterfactuals

`identify_counterfactual` and `identify_conditional_counterfactual` take a
known DAG or ADMG, explicit counterfactual events, a finite categorical state
space for each vertex, and [declared sources](#known-dags-and-acyclic-directed-mixed-graphs).
Self-intervention and contradiction checks can settle an event without data.
The remaining single-world route uses gID. With nontrivial conditioning,
it tries IDC when observation is declared and falls back to a ratio of
gID formulas.

`IdentifiedCounterfactual` and `IdentifiedConditionalCounterfactual` carry a
formula and its definedness premises. Conditional formulas apply on positive
evidence. A logically impossible conditioning event gives
`UndefinedCounterfactualCondition`. `UnresolvedCounterfactual` records an
unsupported query or a route that failed to identify it.

For graph construction, use the [single-world intervention template](SWIG.md).
For the fixing plan of an existing factor, use [CTFIDU source selection](CTFIDU_SOURCE.md).
For AMWN separation and the three rules of Correa and Bareinboim's ICML 2025
paper, use the [counterfactual calculus](COUNTERFACTUAL_CALCULUS.md).
