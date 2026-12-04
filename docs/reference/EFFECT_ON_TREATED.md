# Effect of treatment on the treated

`identify_effect_on_treated` constructs an observational formula for
the conditional probability of specified outcomes under one fixed
treatment value, among units whose observed treatment takes a specified
value. It uses the ancestral district formula in Shpitser and Pearl
(2009), Theorem 2, and the binary-treatment identity in §4.
[Proceedings](https://proceedings.mlr.press/r7/shpitser09a.html) ·
[Author copy](https://ftp.cs.ucla.edu/pub/stat_ser/r349-ett.pdf)

```python
from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    IdentifiedEffectOnTreated,
    identify_effect_on_treated,
)

graph = AcyclicDirectedBidirectedGraph.from_text("X -> Z -> Y; X <-> Y")
result = identify_effect_on_treated(
    graph,
    treatment="X",
    intervention_value="0",
    observed_value="1",
    outcomes={"Y": "1"},
    state_spaces={v: ("0", "1") for v in graph.topology.nodes},
)
assert isinstance(result, IdentifiedEffectOnTreated)
assert result.route == "district"
```

This is Figure 1(a). The formula is equivalent to
`sum_z P(Y=1 | Z=z, X=1) P(Z=z | X=0)`. The mediator's distribution
uses the intervention value (0). The conditional outcome distribution
uses the factual treatment value (1).

## Inputs and results

Pass a known DAG or ADMG, the treatment label and its two categorical
values, and a nonempty mapping of distinct outcome labels to values.
Supply an ordered finite alphabet of strings for each graph vertex.
The treatment and outcome labels are disjoint. The symbolic formula
assumes a compatible recursive structural causal model and a strictly
positive observational joint. The caller supplies the observational
probabilities and checks support.

An `IdentifiedEffectOnTreated` carries a closed `ValueExpression`.
If intervention and observation use the same treatment value, consistency
gives the ordinary conditional probability. If treatment is outside the
outcome ancestral region, the same reduction follows from the absence
of a directed path. Otherwise, the district construction assigns the
observed value to the ancestral district containing the treatment and
the intervention value to every other district factor.

A bidirected path from the treatment to one of its children within the
ancestral region blocks that construction. For binary treatment, an ordinary
ID formula for the marginal intervention effect still suffices. The numerator
is the marginal intervention probability minus the observational joint
probability of the outcomes and treatment at the intervention value.
Divide that difference by the mass of the factual treatment value.
This gives the ETT even for the graph of Figure 3(a) when the treatment is
binary. The formula uses a `ValueDifference` node.

`NonIdentifiedEffectOnTreated` records the graph-level obstruction of
Theorem 2 with its `ETTNonIdentificationWitness.bidirected_path`.
The graph-level conclusion ranges over causal models without fixing the
alphabets. It leaves any further identification from a specified finite
alphabet or additional structural restrictions open. Invalid inputs
raise `CounterfactualDomainError`.

## Verification

The [paper fixtures](../../tests/fixtures/papers/shpitser_pearl_2009_ett.json)
record Figures 1(a) and 3(a). The
[tests](../../tests/python/test_published_treatment_effects.py) compare
both successful routes with direct evaluation over the same exogenous
noise in the factual and intervened worlds. They also check the Figure 3(a)
obstruction when the binary shortcut is unavailable.
