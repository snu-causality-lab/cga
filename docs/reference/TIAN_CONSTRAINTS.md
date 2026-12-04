# Observational equality constraints from a DAG or ADMG

`enumerate_tian_constraints(graph, order=None, max_states=100_000)` returns
the symbolic constraints from Tian and Pearl's §4.2 construction on
one topological order. Each result exposes an `expression`, the
`invariant_in` variables it is independent of, and the kernel vertices
and stage that gave the expression. Hold all other free variables fixed
when comparing its values. The formulas assume the needed observational
conditionals are defined. [Tian and Pearl 2002, §§4–5](https://arxiv.org/pdf/1301.0608#page=6)

```python
from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph, enumerate_tian_constraints,
)

graph = AcyclicDirectedBidirectedGraph.from_text(
    "V1 -> V2 -> V3 -> V4; V1 <-> V3; V1 <-> V4"
)
verma, = [
    row for row in enumerate_tian_constraints(graph)
    if row.vertex == "V4" and row.stage == "district"
]
assert verma.invariant_in == ("V2",)
```

The stages record observational conditional independence, ancestral
marginalization of a district kernel, or its further district
factorization. The procedure can return redundant constraints. It
neither fits a distribution nor decides arbitrary inequalities or
model membership. The budget counts tested descendant subsets and
raises `TianConstraintBudgetExceeded` without returning partial results.

The Fig. 1 regression checks Eq. (1) against exact latent-variable
models, including the additional arrow in Fig. 1(b) that removes the
constraint. The Fig. 3 regression checks the equality obtained after
further district factorization.
[Tests](../../tests/python/test_tian_constraints.py)
