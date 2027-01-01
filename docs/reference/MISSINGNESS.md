# Missing-data graphs

Create a `MissingnessGraph(graph, responses={"X": "RX"})` from a validated
DAG or ADMG. Map each partially observed true variable to its own response
indicator. Vertices outside these pairs are fully observed substantive
variables. Directed arrows out of indicators may go only to other indicators.
Omit the deterministic observation proxies, which are leaves with the true
variable and indicator as parents. In an ADMG, represent unobserved common
causes with bidirected edges.

Supply indicator labels in `responses`. Queries about treatments, outcomes
and partially observed variables use their substantive labels. When evaluating
a formula, use the data's code for the observed state. Saadati and Tian use `1` for that
state, and Mohan, Pearl and Tian use `0`. [Saadati and Tian, §2](https://faculty.sites.iastate.edu/jtian/files/inline-files/ecml-19-cmr.pdf#page=5) ·
[Mohan, Pearl and Tian, Eq. (1)](https://proceedings.neurips.cc/paper/2013/file/0ff8033cf9437c213ee13937b1c4c455-Paper.pdf#page=3)

## Checking m-adjustment sets

`m_adjustment_set_is_valid(graph, treatment, outcome, adjustment)` checks
Saadati and Tian's graphical Definition 8 on a `MissingnessGraph`. Use
disjoint substantive sets, with nonempty treatment and outcome sets.
The published condition uses d-separation in the missingness DAG.
For an ADMG input, CGA evaluates the corresponding tests by m-separation.
The criterion excludes forbidden adjustment vertices and tests separation
in the proper back-door and treatment-cut graphs using the indicators for the
partially observed variables in the three supplied sets.

`iter_m_adjustment_sets(graph, treatment, outcome, allowed=...)` lists all
sets satisfying Definition 8 within the supplied allowed set. It considers
subsets of eligible substantive vertices by size. This exact search may take
exponential time. It includes the empty set in the isolated-indicator
example where the printed Algorithm 1 produces no output.

```python
from causal_graph_algorithms import (
    DAG, DirectedBidirectedGraph, MissingnessGraph, iter_m_adjustment_sets,
)

dag = DAG.from_graph(DirectedBidirectedGraph(
    nodes=("X", "M", "Y", "R"),
    directed=(("X", "M"), ("M", "Y")),
))
graph = MissingnessGraph(dag, {"M": "R"})
assert list(iter_m_adjustment_sets(graph, "X", "Y")) == [()]
```

These operations concern the graphical criterion. Evaluating a recovery
formula requires the observed data distribution and support for its cells.
[Saadati and Tian, Definition 8](https://faculty.sites.iastate.edu/jtian/files/inline-files/ecml-19-cmr.pdf#page=10) ·
[OCS counterexample and proof scope](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/saadati-tian-2019-m-adjustment.md)

## Recovering the target joint

`mohan_joint_recovery_factors(model)` implements the graphical criterion
and denominator readout for Theorem 2 and Equation (6). Indicator-to-indicator
edges and bidirected edges incident to indicators raise `GraphValidationError`.
Within the supported domain, `None` means a true variable directly causes its
own indicator. Otherwise, each returned `MohanResponseFactor` names the
indicator, its substantive parents, and the response indicators that must
take their observed state to reveal any partially observed parents.

To evaluate the functional, take the joint cell for the substantive values
and all indicators in their observed state. Divide by the product of the
returned response probabilities, assuming positive complete-case support and
the paper's model.
[Mohan, Pearl and Tian (2013), Theorem 2 and Eq. (6)](https://proceedings.neurips.cc/paper/2013/file/0ff8033cf9437c213ee13937b1c4c455-Paper.pdf)

## Recovering the full law

`find_colluding_path(model, "X")` returns a path from the true variable to
its indicator whose interior vertices are all colliders. A direct edge
counts, and `None` means no colluding path was found for that variable.
`missing_data_full_law_obstructions(model)` maps each obstructed variable
to one path. An empty mapping means the joint of substantive variables and
response indicators is recoverable under the paper's missing-data ADMG and
positivity assumptions. Some target distributions are recoverable even
when the full law is obstructed.
[Nabi, Bhattacharya and Shpitser (2020), §6, Theorems 3–4](https://proceedings.mlr.press/v119/nabi20a.html)

## Direct testability of conditional independence

`mohan_direct_test_witnesses(model, X, Y, Z)` returns the members of `Y`
that can be varied in a complete-case comparison under the three
conditions of Theorem 1. Response indicators needed to observe a variable
in any of the three sets remain fixed at their observed value. The three sets
must be pairwise disjoint, with both `X` and `Y` nonempty. An empty result
leaves other ways of testing the model open. Apply separate checks for
graphical implication and statistical support.
[Mohan and Pearl (2014), §3.1](https://proceedings.mlr.press/v33/mohan14.html)

## Binary independence from one partly observed variable

`mohan_binary_independence_interval(first, second)` checks whether the
observed table can be completed so that fully observed binary `X` is
independent of partly observed binary `Y`. Supply one row per value of
`X`, ordered as observed zero, observed one, and missing. Cells are
nonnegative integers or `Fraction` values, with positive mass in each row.
The returned pair gives the inclusive bounds for the common probability
of `Y = 0` under independence. An empty intersection, returned as `None`,
rules out independence.
[Mohan and Pearl (2014), Theorem 3 and Table 2](https://proceedings.mlr.press/v33/mohan14.pdf)
