# Minimal LWF separators

`find_minimal_lwf_separator(graph, left, right, allowed=...)` searches a
validated [chain graph](CHAIN_GRAPHS.md) under the LWF interpretation. Pass
two distinct endpoint labels. The optional allowed set excludes the
endpoints and defaults to all other vertices. The result is a tuple in
graph vertex order, including an empty tuple when the endpoints already
separate. `None` means no subset of the allowed set separates them.

The search intersects the allowed set with the ancestors of the endpoints
and checks it in their ancestral moral graph. If the set separates, two
boundary searches in the same moral graph give an inclusion-minimal subset.
`lwf_separator_is_minimal(graph, left, right, given)` checks separation and
whether every member of the supplied set is indispensable. These operations
follow the ancestral reduction and Algorithms 1–3 of Javidian and Valtorta.
[Propositions 7–8](https://proceedings.mlr.press/v72/javidian18a/javidian18a.pdf#page=3) ·
[Algorithms 1–2 and Theorem 12](https://proceedings.mlr.press/v72/javidian18a/javidian18a.pdf#page=5) ·
[Algorithm 3](https://proceedings.mlr.press/v72/javidian18a/javidian18a.pdf#page=6)

```python
from causal_graph_algorithms import (
    ChainGraph, EndpointMarkedGraph, find_minimal_lwf_separator, lwf_separator_is_minimal,
)

graph = ChainGraph.from_graph(EndpointMarkedGraph.from_text(
    "A --> B; B --- C; B --- E; C --> D; E --> D"
))

assert find_minimal_lwf_separator(graph, "A", "D", allowed=("C", "E")) == ("C", "E")
assert find_minimal_lwf_separator(graph, "A", "D", allowed="C") is None
assert lwf_separator_is_minimal(graph, "A", "D", "B")
assert lwf_separator_is_minimal(graph, "A", "D", ("C", "E"))
```

The example has inclusion-minimal separators of sizes one and two.
The allowed set can exclude the smaller separator and leave the larger
one available.
