# Observational identification of path-specific effects

`identify_path_specific_effect` uses the recanting district criterion
and district product in Shpitser (2013), Theorems 3–4. It returns a symbolic
formula for the joint outcome assignment under specified active and baseline
treatment values. This is a probability of a path-specific response.
[Journal article](https://doi.org/10.1111/cogs.12058) ·
[Author preprint, Definition 2](https://arxiv.org/pdf/1205.0241v2#page=28) · [Theorem 3](https://arxiv.org/pdf/1205.0241v2#page=29) · [Theorem 4](https://arxiv.org/pdf/1205.0241v2#page=31)

```python
from causal_graph_algorithms import DAG, IdentifiedPathSpecificEffect, identify_path_specific_effect

graph = DAG.from_text("A -> M -> Y; A -> Y")
result = identify_path_specific_effect(
    graph,
    active={"A": "1"},
    baseline={"A": "0"},
    selected_paths=[("A", "M", "Y")],
    outcomes={"Y": "1"},
    state_spaces={v: ("0", "1") for v in graph.topology.nodes},
)
assert isinstance(result, IdentifiedPathSpecificEffect)
```

The formula in this example is
`sum_m P(Y=1 | A=0, M=m) P(M=m | A=1)`.
Each proper path listed in `selected_paths` uses its treatment's active
value. All other proper paths use the baseline value. A proper path
starts at a treatment, follows at least one directed edge, ends at an
outcome, and encounters no later treatment. An empty path collection
sets all relevant arrows to baseline. Equal active and baseline values
for a treatment give one setting on all of its paths.

## Inputs and results

Use a known DAG or ADMG and a compatible recursive structural causal
model. The active and baseline mappings assign the same nonempty set of
treatments. Outcomes are a nonempty assignment disjoint from treatments.
Supply an ordered finite categorical alphabet for each vertex. The
observational joint must be strictly positive. Malformed input raises
`CounterfactualDomainError`.

`IdentifiedPathSpecificEffect.formula` is a closed `ValueExpression`
using only observational probability leaves. The implementation removes
treatment vertices, retains the outcomes and their ancestors in the
remaining graph, and decomposes that region into districts. It identifies
each district kernel by intervening on the district's external parents.
The kernel for each district then assigns the active or baseline value as
required by its paths. The result sums over the ancestral nonoutcomes.

`NonIdentifiedPathSpecificEffect` records one of two graph-level reasons.

| Reason | Evidence |
| --- | --- |
| `recanting_district` | `RecantingDistrictWitness` gives a treatment, one district and two proper paths requesting distinct treatment values. |
| `total_effect_nonidentified` | `HedgeWitness` certifies the ordinary joint intervention query used in Theorem 4. |

Those reasons concern the graph's causal model class. Additional functional
or fixed-alphabet restrictions can change a particular numerical decision.
Use [the recanting-district checker](PUBLISHED_IDENTIFICATION.md#recanting-districts)
if only the graphical path conflict is needed.

## Verification

The [paper regressions](../../tests/python/test_recanting_district.py)
transcribe the graphs and path selection for Figure 4 and both Figure 5
panels. The [identification tests](../../tests/python/test_published_treatment_effects.py)
exercise those positives and negatives and compare the returned Figure 4
formula with a separate exact finite SCM computation. The
[Open Causal Science companion](https://github.com/snu-causality-lab/open-causal-science/blob/51af06a9f7e0691cbfcc7e9fee8f81c0be8d6f29/docs/papers/shpitser-2013-longitudinal-mediation.md)
checks the recanting-district criterion.
