# Enumerating DAG extensions

`iter_dag_extensions(graph)` yields the DAGs represented by a validated
`CPDAG` or `MPDAG`. Every result has the input skeleton and unshielded
colliders and respects its directed edges. The iterator yields each DAG
once, preserves the graph's vertex order, and uses that order to break
search ties. A graph with no vertices has one extension, the empty DAG.

```python
from causal_graph_algorithms import EndpointMarkedGraph, MPDAG, iter_dag_extensions

graph = MPDAG.from_graph(EndpointMarkedGraph.from_text(
    "X -> Y; X --- Z; Y --- Z"
))
extensions = list(iter_dag_extensions(graph))
assert len(extensions) == 3
assert all(("X", "Y") in dag.topology.directed for dag in extensions)
```

The search follows MCS-ENUM. It branches over the connected component of a
highest-score vertex among tied eligible vertices. In an MPDAG, the search
uses the skeleton of each undirected component's induced subgraph (a
bucket), and an eligible vertex has no unvisited parent in its bucket.
Existing arrows between buckets remain fixed. The Python implementation
scans scores and sorts the alternatives in each search frame. Streaming
keeps the current search stack and graph state, with no cache of emitted
DAGs.
[Wienöbst et al. (2023), Algorithm 1](https://arxiv.org/pdf/2301.12212v2#page=4) ·
[Algorithm 6](https://arxiv.org/pdf/2301.12212v2#page=12) · [Algorithm 7](https://arxiv.org/pdf/2301.12212v2#page=13)

The regressions check all six DAGs from Figure 1 and the ten extensions of
the MPDAG in Figure 3 against independent orientation enumeration. For a
CPDAG, the [count and uniform sampler](CPDAG_SAMPLING.md) support workflows
that only need the class size or a random member.
[Figure 1](https://arxiv.org/pdf/2301.12212v2#page=1) ·
[Figure 3](https://arxiv.org/pdf/2301.12212v2#page=5)
