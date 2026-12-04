# Pruning before observational ID

`id_pruning_plan` implements the graph reduction in Corollary 11 of
[Tikka and Karvanen (2018)](https://www.jmlr.org/papers/volume18/17-563/17-563.pdf#page=10).
It uses the validated DAG or ADMG and the disjoint treatment and outcome sets
from [observational ID](PUBLISHED_IDENTIFICATION.md#known-dags-and-acyclic-directed-mixed-graphs).

Start with the outcome-ancestral subgraph, as in ordinary ID. In that graph,
delete directed edges into the interventions and bidirected edges incident to
them. Traversing the remaining edges in either direction, find the vertices
unreachable from every outcome. These are the candidate ancestors to drop.
The plan compares the induced graph on the retained vertices with the latent
projection onto the same vertices. It applies the reduction only when the
marked edges agree. The projection-only edges in a rejected plan explain
why the two graphs differ.

```python
from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph,
    IdentifiedEffect,
    id_pruning_plan,
    identify_causal_effect_with_pruning,
)

# Tikka and Karvanen (2018), Figure 2(a).
graph = AcyclicDirectedBidirectedGraph.from_text(
    "W1 -> W2; W1 -> X; W2 -> X; X -> Z -> Y; W1 <-> W2; W1 <-> X; X <-> Y"
)
plan = id_pruning_plan(graph, outcomes="Y", interventions="X")
assert plan.applied
assert plan.candidates == ("W1", "W2")
assert plan.reduced_graph.topology.nodes == ("X", "Z", "Y")
result = identify_causal_effect_with_pruning(graph, outcomes="Y", interventions="X")
assert isinstance(result, IdentifiedEffect)
assert result.graph is graph
```

`identify_causal_effect_with_pruning` runs ID on the selected graph.
Successful formulas describe the original query using marginals and
conditionals of the full observational source. The query metadata retains
every original intervention, including dropped interventions such as
`W1` in Figure 3. If a reduced ID call fails, the wrapper runs ordinary
ID on the original graph to obtain an original-query hedge. A rejected
pruning plan uses the original graph directly.

The [paper fixture](../../tests/fixtures/papers/tikka_karvanen_2018_pruning.json)
records Figures 2–4 and the source PDF hash. In Figure 4, omitting `W` adds
`X1 <-> X2` to the latent projection, so the plan retains `W`.
[Tests](../../tests/python/test_id_pruning.py) compare each returned formula
against exact interventions in independently evaluated finite SCMs.
