# Quickstart

These examples ask how intervening on `X` changes the distribution of `Y`.
They use the same query `P(Y | do(X))` with different graphs and sources of
data. [Install CGA](../README.md#install) from this checkout or its matching
wheel. Start Python by running `python` in the activated environment, then run
the blocks in order in that session. The examples use graph labels as inputs.
When CGA returns a formula, evaluating it requires the distributions named in
that formula.

## Find an adjustment set

The observed common cause `Z` affects both `X` and `Y`. Use
`DAG.from_text` to construct a validated directed acyclic graph.

```python
from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    AdjustmentNotFound,
    AdjustmentSet,
    DAG,
    IdentifiedEffect,
    IdentifiedGeneralizedEffect,
    NonIdentifiedEffect,
    find_adjustment_set,
    identify_causal_effect,
    identify_generalized_causal_effect,
    probability_expression_to_tex,
)

query = {"interventions": "X", "outcomes": "Y"}
confounded = DAG.from_text("Z --> X --> Y; Z --> Y")
adjustment = find_adjustment_set(confounded, **query)
assert isinstance(adjustment, AdjustmentSet)
assert adjustment.vertices == ("Z",)

unconfounded = DAG.from_text("X --> Y")
empty_adjustment = find_adjustment_set(unconfounded, **query)
assert isinstance(empty_adjustment, AdjustmentSet)
assert empty_adjustment.vertices == ()
```

Adjust for `Z` by averaging `P(Y | X, Z)` over `P(Z)`. An
`AdjustmentSet` with `vertices=()` means the empty set works.

## Identify the effect through a mediator

Now `M` mediates the effect, and `X <-> Y` represents unmeasured
confounding. Use an acyclic directed mixed graph to represent both edge types.

```python
frontdoor = AcyclicDirectedBidirectedGraph.from_text("X --> M --> Y; X <-> Y")
adjustment = find_adjustment_set(frontdoor, **query)
assert isinstance(adjustment, AdjustmentNotFound)
assert adjustment.reason == "no_separator"

identified = identify_causal_effect(frontdoor, **query)
assert isinstance(identified, IdentifiedEffect)
assert (identified.interventions, identified.outcomes) == (("X",), ("Y",))
print(probability_expression_to_tex(identified.formula))
```

`AdjustmentNotFound` reports failure of ordinary adjustment. The ID
algorithm for causal identification takes the graph and query labels and
returns the front-door expression. You can evaluate it from the observational
joint distribution.

$$
\sum_m P(m\mid x)\sum_{x'} P(x')P(y\mid x',m).
$$

## Read a nonidentification witness

Add a direct arrow from `X` to `Y` to see what the same ID query returns.

```python
direct = AcyclicDirectedBidirectedGraph.from_text(
    "X --> M --> Y; X --> Y; X <-> Y"
)
nonidentified = identify_causal_effect(direct, **query)
assert isinstance(nonidentified, NonIdentifiedEffect)
hedge = nonidentified.witness
assert (hedge.interventions, hedge.outcomes) == (("X",), ("Y",))
assert hedge.inner_vertices == ("Y",)
assert hedge.outer_vertices == ("X", "Y")
```

The hedge certifies that this query is nonidentified from the observed
joint under the graph's model. A malformed ID query, such as one with
overlapping intervention and outcome sets, raises `IdentificationDomainError`.

## Declare an experimental source

Suppose an experiment supplies the complete distribution
`P(M, Y | do(X=x))` for every value of `x`. Declare `X` as the experimental
target in `experiment_interventions`. Generalized ID assumes a model with
finite observed domains and a strictly positive observational joint. Here the
declared source is the experiment on `X` alone.
[Identification and data requirements](reference/PUBLISHED_IDENTIFICATION.md)

```python
sources = (("X",),)
experimental = identify_generalized_causal_effect(
    direct, experiment_interventions=sources, **query
)
assert isinstance(experimental, IdentifiedGeneralizedEffect)
assert (experimental.interventions, experimental.outcomes) == (("X",), ("Y",))
assert experimental.experiment_interventions == sources
print(probability_expression_to_tex(experimental.formula))
```

The formula marginalizes the declared experimental distribution over `M`.
Writing `P_X` for the kernel at `do(X=x)`, the displayed expression is
$\sum_m P_X(m)P_X(y\mid m)$.
