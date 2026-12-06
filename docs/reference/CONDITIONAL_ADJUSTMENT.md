# Conditional adjustment in a graph equivalence class

`conditional_adjustment_set_is_valid` and `find_conditional_adjustment_set`
implement LaPlante–Perković, [AISTATS 2024](https://proceedings.mlr.press/v238/laplante24a.html),
Definitions 1, 2 and 7, Theorems 3/9 and the constructions in Theorems 5(a)/10.

```python
from causal_graph_algorithms import (
    DAG, ConditionalAdjustmentSet, find_conditional_adjustment_set,
)

graph = DAG.from_text("C -> X; C -> Y; X -> Y")
result = find_conditional_adjustment_set(
    graph, interventions="X", outcomes="Y", conditioned_on="C",
)
assert isinstance(result, ConditionalAdjustmentSet)
assert result.vertices == ()
```

The accepted graph is a factory-validated `DAG`, `CPDAG`, `MPDAG`, or no-selection
`CausalPAG`. Raw endpoint topology, raw directed-bidirected topology, MAGs and
selection PAGs are rejected. The labels X, Y and Z are pairwise disjoint, with
nonempty treatment/outcome sets; Z may be empty. Every conditioning vertex must
lie outside the graph's **possible descendants of X**. The condition is checked
using the source's nonlocal definition: a possible directed path has no arrowhead
at an earlier vertex from any later vertex, including a chord.
[Example contrasting the two path definitions](GRAPH_OPERATIONS.md#ancestry-and-possible-paths)

```text
conditional_adjustment_set_is_valid(
    graph, *, interventions, outcomes, conditioned_on, adjustment,
    max_path_states=100_000,
)
find_conditional_adjustment_set(
    graph, *, interventions, outcomes, conditioned_on,
    max_path_states=100_000,
)
```

These functions, `ConditionalAdjustmentSet`, `ConditionalAdjustmentNotFound`,
`ConditionalAdjustmentResult`, `ConditionalAdjustmentDomainError` and
`ConditionalAdjustmentResourceLimitError` are exported from
`causal_graph_algorithms`. A string means one vertex label; other iterables
supply label sets. DAG/CPDAG inputs use the MPDAG case of the criterion and
construction below. `conditioned_on` supplies the fixed set Z. The candidate S
is supplied as keyword `adjustment` and is summed out in the formula.

The checker tests whether a supplied S identifies

```text
P(Y | do(X), Z) = sum_S P(Y | X, Z, S) P(S | Z).
```

An empty S gives `P(Y | X,Z)`. Completeness is for this functional under the
stated conditioning premise. The checker returns `False` for an invalid S,
including one that overlaps X, Y, or Z. Unknown labels and overlap among X, Y,
and Z raise `ConditionalAdjustmentDomainError`. For general conditional
identification in a known DAG or ADMG, see
[IDC](PUBLISHED_IDENTIFICATION.md#known-dags-and-acyclic-directed-mixed-graphs).

The constructor returns the explicit source set. For an MPDAG it is
`[PossAn(X∪Y) ∪ An(Z)] \ [Forb(X,Y)∪X∪Y∪Z]`; for a PAG it replaces `An(Z)`
with `PossAn(Z)`. `ConditionalAdjustmentSet` contains the original graph/query,
the selected `vertices` and the immutable observational `formula` in the existing
probability IR. `ConditionalAdjustmentNotFound.reason` is `not_amenable` or
`no_adjustment_set`; both concern this adjustment class. No minimality, measurement
cost, efficiency or finite-sample claim is made. All represented labels are
eligible for construction; there is no implicit unmeasurable-variable mask.

The caller supplies the causal interpretation and the compatibility and support
assumptions needed to evaluate the symbolic formula, including positivity.

Literal path traversal preserves the source definitions and can take exponential
time/space. `max_path_states=100_000` bounds cumulative enqueued path prefixes in
one call. The positive integer limit is explicit; exhaustion raises
`ConditionalAdjustmentResourceLimitError`, never a mathematical negative. This is
not a wall-time or whole-process memory bound. Returned values are frozen,
factory-created, copy by identity and reject pickle.

The [paper examples](../../tests/python/test_conditional_mpdag_paper_examples.py)
cover Examples 1–4 with exact finite-law checks, and the endpoint round trip
and `{V2,V4}` construction in Figure 3/Example 6. The
[contract tests](../../tests/python/test_conditional_adjustment_extensions.py)
cover PAG visibility. An
[independent replay](../../tests/python/test_mpdag_independent_replay.py)
checks adjustment by testing the DAGs in three-node equivalence classes.
