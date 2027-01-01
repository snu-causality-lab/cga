# Tiered background knowledge

`tiered_mpdag(graph, tiers)` restricts an observational `CPDAG` to DAGs
whose arrows respect the supplied temporal or causal order. Pass the tiers
from earliest to latest. Each tier is a nonempty collection of labels, and
each graph vertex must occur in exactly one tier. Labels within a tier
have no relative order.

Every existing cross-tier adjacency must point from the earlier to the
later tier. New adjacencies cannot enter the class. The implementation
passes the implied forbidden directions to `meek_closure`, which validates
the restricted extension set and completes the orientations with Meek's
rules. Bang and Didelez show that Rule 1 alone suffices after imposing
consistent tiered knowledge on a CPDAG.
[Algorithm 1](https://proceedings.mlr.press/v216/bang23a/bang23a.pdf#page=2) ·
[Definition 3](https://proceedings.mlr.press/v216/bang23a/bang23a.pdf#page=3) ·
[Lemma 1](https://proceedings.mlr.press/v216/bang23a/bang23a.pdf#page=4)

Figures 1 and 2 give three tiers. The order orients `A → C` and `C → F`.
Rule 1 then orients `C → D` and `F → G`.

```python
from causal_graph_algorithms import CPDAG, EndpointMarkedGraph, Mark, MPDAG, tiered_mpdag

graph = CPDAG.from_graph(EndpointMarkedGraph.from_text(
    "A --- B; A --- C; C --- D; C --- F; F --- G; B --> E; D --> E"
))
result = tiered_mpdag(graph, (("A", "B"), ("C", "D", "E"), ("F", "G")))
assert isinstance(result, MPDAG)
assert result.topology.edge("A", "B") == (Mark.TAIL, Mark.TAIL)
assert result.topology.edge("C", "D") == (Mark.TAIL, Mark.ARROW)
```

[Bang and Didelez, Example 2](https://proceedings.mlr.press/v216/bang23a/bang23a.pdf#page=3) · [Figure 2](https://proceedings.mlr.press/v216/bang23a/bang23a.pdf#page=4)

A malformed partition raises `PDAGDomainError`. A valid partition that
has no consistent DAG extension returns `NoConsistentExtension` with reason
`"background_inconsistent"`.
