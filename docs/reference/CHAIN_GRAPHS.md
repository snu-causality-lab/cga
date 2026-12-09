# Chain graphs

To compare the examples with the Lean exports, run
`python tests/compare_lean_graph_operations.py /path/to/open-causal-science/replay/fixtures --chain-graphs`
from the CGA repository root. The directory must contain the three basic
graph operation fixtures and `chain-graphs.json`.

`ChainGraph.from_graph(topology)` validates an `EndpointMarkedGraph` with
directed arrows and undirected lines. When each undirected component is
contracted, every arrow joins distinct components and the arrows form a DAG.
Invalid edge marks or a semidirected cycle raise `GraphValidationError`.
[Frydenberg, The Chain Graph Markov Property](https://www.jstor.org/stable/4616181)

## LWF separation

`lwf_separated(graph, left, right, given=())` handles singleton endpoints.
`lwf_separated_sets` accepts two nonempty vertex sets. The endpoints and
conditioning set must be pairwise disjoint.

The ancestral closure starts at the endpoints and conditioning vertices and
follows undirected lines and arrow parents. In the induced graph on this
closure, moralization joins each pair of parents of a component, even if the
arrows enter different members of the component. It also makes the existing
arrows undirected. The query is separated when no path connects the endpoints
after deleting the conditioning vertices.
[LWF global separation, Definition 6](https://proceedings.mlr.press/v72/javidian18a/javidian18a.pdf#page=3) ·
[OCS companion](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/frydenberg-1990-chain-graph-markov.md)

```python
from causal_graph_algorithms import ChainGraph, EndpointMarkedGraph, lwf_separated

graph = ChainGraph.from_graph(EndpointMarkedGraph.from_text("A --> B; B --- C"))
assert not lwf_separated(graph, "A", "C")
assert lwf_separated(graph, "A", "C", ("B",))
```

## Minimal complexes

`lwf_minimal_complexes(graph)` returns the induced paths with arrows into
the interior from both ends and undirected lines between the interior
vertices. There is at least one interior vertex. On a DAG these are the
unshielded colliders. Each path starts at whichever endpoint appears first
in the declared vertex order, and the collection is sorted in that order.
Enumeration can take exponential time.
[Frydenberg, Theorem 5.6](https://www.jstor.org/stable/4616181) ·
[OCS minimal-complex definition](https://github.com/snu-causality-lab/open-causal-science/blob/main/OpenCausalScience/Papers/Frydenberg1990/MinimalComplex.lean)

```python
from causal_graph_algorithms import ChainGraph, EndpointMarkedGraph, lwf_minimal_complexes

graph = ChainGraph.from_graph(EndpointMarkedGraph.from_text("A --> B; B --- C; D --> C"))
assert lwf_minimal_complexes(graph) == (("A", "B", "C", "D"),)
```
