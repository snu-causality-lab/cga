# ADMG to MAG projection

`admg_to_mag(graph)` returns a validated `MaximalAncestralGraph` from a
validated DAG or acyclic directed-bidirected graph, including inputs with bows.
The result has the same vertices, directed ancestry and observational
m-separations. The operation can add adjacencies and change their endpoint
marks. For causal effect identification, use the ADMG that represents the
causal assumptions. [Hu and Evans (2020), §3.3, Lemma 3.7 and Algorithm 2](https://proceedings.mlr.press/v124/hu20a/hu20a.pdf)

```python
from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, Mark, admg_to_mag

graph = AcyclicDirectedBidirectedGraph.from_text("A -> B; B -> C; A <-> C")
mag = admg_to_mag(graph)
assert mag.topology.edge("A", "C") == (Mark.TAIL, Mark.ARROW)
```

Directed edges into a vertex come from its singleton tail. Compute that
tail by finding the vertex's bidirected district among its directed
ancestors and adding the district's external parents. The other vertices
in that district also belong to the tail. A pair with neither vertex
ancestral to the other gets a bidirected edge exactly when it is connected
by bidirected edges within the ancestors of the pair. This is the
two-vertex head criterion. The MAG constructor checks the result.
Other input graph views and raw topologies raise `AncestralDomainError`.

The [paper fixture](../../tests/fixtures/papers/hu_evans_2020_mag_projection.json)
records the drawn edges in all three Figure 2 panels. Panel (i) adds
`1 <-> 2`, panel (ii) becomes a directed triangle, and panel (iii)
already has the projected marks. The
[tests](../../tests/python/test_admg_to_mag.py) compare observational
separations with a literal edge-marked path oracle and check ancestry
by simple directed paths. This covers the published panels and all
4,096 four-vertex ADMGs compatible with one fixed directed order.
