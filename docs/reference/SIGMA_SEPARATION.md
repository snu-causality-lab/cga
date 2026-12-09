# σ-separation

`sigma_separated` tests two vertices of a `DirectedBidirectedGraph`.
`sigma_separated_sets` tests whether every vertex in one endpoint set is
separated from every vertex in the other. The endpoint sets are nonempty.
The endpoint sets and conditioning set are pairwise disjoint.

The search follows marked walks. A collider must be an ancestor of a
conditioned vertex, including itself. At a conditioned noncollider, each
incident tail on the walk must point within that vertex’s directed strongly
connected component. Bidirected edges contribute arrowheads and leave those
components unchanged. The same vertex can occur more than once with different
incident marks. [Mooij and Claassen (2020), supplement Definition 8](https://proceedings.mlr.press/v124/m-mooij20a/m-mooij20a-supp.pdf#page=11)

```python
from causal_graph_algorithms import DirectedBidirectedGraph, sigma_separated

graph = DirectedBidirectedGraph(
    nodes=("X", "A", "B", "Y"),
    directed=(("X", "A"), ("A", "B"), ("B", "A"), ("A", "Y")),
)

assert not sigma_separated(graph, "X", "B", given=("A",))
assert sigma_separated(graph, "X", "Y", given=("A",))
```

In the example, the tail at `A` points within the `{A, B}` component on
`X → A → B` and leaves it on `X → A → Y`. For an acyclic directed mixed
graph, every component is a singleton and the result equals `m_separated`
on its acyclic view. The regression tests compare 11 queries on the cyclic
graph and both acyclic panels in Figure 2. [Paper, Figure 2](https://proceedings.mlr.press/v124/m-mooij20a/m-mooij20a.pdf#page=5) ·
[OCS figure checks](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/mooij-claassen-2020-cyclic-fci.md#figure-2)
