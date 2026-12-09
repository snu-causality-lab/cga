# PC-stable skeleton search

`pc_stable_skeleton(nodes, oracle)` implements the adjacency step of PC-stable
from Colombo and Maathuis (2014), Algorithm 4.1. Start with all vertices
adjacent. At each conditioning size, take a snapshot of each adjacency set
and use it for every query at that level. A positive CI decision removes the
edge and records the first separating set. With a fixed decision for every
query, the skeleton is independent of the supplied vertex order. The
recorded separating sets can depend on that order.
[Algorithm 4.1 and Example 4](https://jmlr.org/papers/volume15/colombo14a/colombo14a.pdf#page=13) ·
[OCS companion](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/colombo-maathuis-2014-order-independent-pc.md)

Supply an ordered iterable of unique labels and a `CIOracle` returning a
Boolean for each singleton-endpoint `CIStatement`. The result is a
`PCStableSkeleton` with an undirected `EndpointMarkedGraph` and a read-only
mapping from unordered deleted pairs to their separating tuples. An empty
tuple records marginal independence. The graph keeps the supplied vertex
order, and the search uses that order for ties.

```python
from causal_graph_algorithms import DAG, SeparationCIOracle, pc_stable_skeleton

dag = DAG.from_text("A -> B; C -> B")
result = pc_stable_skeleton(dag.topology.nodes, SeparationCIOracle(dag))
assert result.skeleton.edge("A", "B") is not None
assert result.skeleton.edge("A", "C") is None
assert result.separating_sets[frozenset(("A", "C"))] == ()
```

The unrestricted search returns the true skeleton when the oracle gives the
exact CI model of a DAG on the supplied vertices. To limit the search, set
`max_conditioning_size` to a nonnegative integer. The limit is inclusive,
and the result then describes the deletions found through that level. The
operation returns the skeleton and separating sets. Orientation is a
separate step of PC.
[Theorems 2–3 and Section 4.1](https://jmlr.org/papers/volume15/colombo14a/colombo14a.pdf#page=12)
