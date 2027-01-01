# Experimental design

To choose experiments as cut orientations become available, see [active causal discovery](ACTIVE_DESIGN.md).
For effect identification across multiple districts or experiments that measure different variables, see [graph algorithms for intervention design](INTERVENTION_ALGORITHMS.md).

## A minimum-cost intervention for one district

`hedge_hull(graph, target)` computes the fixed point in Algorithm 1 of Akbari,
Etesami and Kiyavash (2025) by alternating directed ancestor restriction and
bidirected component restriction. It returns the target together with the
union of its proper hedges. When there is no proper hedge, the algorithm
returns the target, the base case used in Appendix E. The result lists
vertices in their declared graph order.

`find_minimum_cost_intervention(graph, target, costs=..., allowed=...)`
computes a single intervention set $A$ for identifying
$Q[S] = P(S \mid do(V \setminus S))$ from the interventional kernel
$Q[V \setminus A]$ in the paper’s positive semi-Markovian model class. The input is a
validated `AcyclicDirectedBidirectedGraph`. Both operations take a vertex name or an
iterable of names for the nonempty target `S`, which must be
bidirected-connected in the induced graph. Lemma 3 turns the search into a weighted
hitting set problem for the proper hedges of `S` with `S` removed from
each hedge. The implementation branches on the current hedge hull whenever
it strictly contains `S`, then recomputes the hull after deleting each
candidate. The search is exact and can take exponential time.

Supply a mapping from vertex names to nonnegative integer or `Fraction`
costs. An omitted cost defaults to one. By default, all vertices outside the
target are eligible. Use `allowed` to restrict the search to an eligible
vertex or an iterable of eligible vertices.
A successful `MinimumCostIntervention` gives the intervention labels in `.vertices`
and their exact `Fraction` cost in `.total_cost`. An empty `.vertices` means
that the observational distribution suffices. `None` means the allowed
vertices cannot hit every hedge. Ties are resolved by the number of intervened
vertices and then by the declared vertex order.

The paper's Figure 2(a) and §3.3 example give the two hedge differences
`{v1, v2}` and `{v2}` for `S = {s1, s2}`. Choosing `v2`
suffices. [JMLR 2025](https://jmlr.org/papers/v26/22-1516.html)

## Comparing interventional equivalence of DAGs

`dag_intervention_markov_equivalent(left, right, targets)` implements the
cut-graph criterion of Hauser and Bühlmann (2012), Theorem 10. The paper's
statistical interpretation uses positive densities and perfect interventions. For each
regime, remove incoming arrows at its perfect-intervention targets and compare
the resulting skeletons and unshielded colliders. Regimes can have multiple
targets. The collection must leave each vertex untouched in at least one
regime. For example, `targets=[(), ("4",)]` supplies an observational
regime and a regime that intervenes on vertex `4`. The comparison returns
`False` immediately if the DAGs have different vertex labels. For DAGs on the
same labels, empty or nonconservative collections raise
`MarkovEquivalenceDomainError`, and unknown target labels raise
`GraphValidationError`.

In Figure 2, all three DAGs agree observationally. With the observational
regime and intervention on vertex 4, only the first two are still equivalent.
[Hauser and Bühlmann, JMLR 2012](https://www.jmlr.org/papers/v13/hauser12a.html)

## Checking a design on a known skeleton

`unseparated_skeleton_edges(graph, targets=...)` checks a fixed design of
known perfect interventions. An experiment separates a skeleton edge when it
targets exactly one endpoint. The function lists edges that no supplied
experiment separates, with the endpoints and edges in graph vertex order.
Pass a `DAG`, `PDAG`, or `CPDAG`. The check uses the underlying skeleton
and considers every DAG orientation of that skeleton.

An empty result means that the observational and intervention graphical
signatures distinguish every DAG on the skeleton. A nonempty result gives
edges that can be reversed in some indistinguishable pair of DAGs. Each
entry in `targets` is a vertex label or an iterable of labels for one
experiment. An empty design is allowed and each vertex label must be in
the graph. [Kocaoglu, Dimakis and Vishwanath, Theorem 1](https://proceedings.mlr.press/v70/kocaoglu17a/kocaoglu17a.pdf#page=4)

The two experiments in Figure 1's graph-separating design suffice. Using
only its first experiment leaves two edges unseparated.

```python
from causal_graph_algorithms import EndpointMarkedGraph, PDAG, unseparated_skeleton_edges

skeleton = PDAG(EndpointMarkedGraph.from_text(
    "U1 --- U2; U1 --- U3; U1 --- U4; U1 --- U5; "
    "U2 --- U3; U2 --- U5; U3 --- U4"
))
design = (("U1", "U3"), ("U2", "U3"))
assert unseparated_skeleton_edges(skeleton, targets=design) == ()
assert unseparated_skeleton_edges(skeleton, targets=design[:1]) == (
    ("U1", "U3"), ("U2", "U5"),
)
```

Open Causal Science proves the skeleton criterion and checks the two
designs in Figure 1 in Lean. [Lean companion](https://github.com/snu-causality-lab/open-causal-science/blob/51af06a9f7e0691cbfcc7e9fee8f81c0be8d6f29/docs/papers/kocaoglu-et-al-2017-cost-optimal-graph-learning.md)

## Designing fixed interventions on a CPDAG

`minimum_cpdag_intervention_targets(graph)` takes an observational `CPDAG`
and returns a tuple of perfect intervention target sets fixed in advance.
It colors the undirected components using a perfect elimination order and
assigns each vertex a binary code for its color. Each experiment targets
the vertices with a one in the corresponding position. The number of
experiments is $\lceil\log_2\omega\rceil$, where $\omega$ is the largest clique
of unresolved edges, with zero returned targets when all edges are oriented.
Figure 4 has a four-clique and requires two experiments. The implementation
uses colors starting at zero, which fits the two bits at this boundary.
[Hauser and Bühlmann, Corollary 2](https://arxiv.org/pdf/1205.4174v3#page=7) · [Figure 4](https://arxiv.org/pdf/1205.4174v3#page=8) ·
[OCS companion](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/hauser-buhlmann-2014-active-learning.md)

## Designing minimum-cost interventions on a chordal skeleton

`find_minimum_cost_skeleton_design(graph, costs=...)` takes an undirected,
chordal `EndpointMarkedGraph`. It returns a `MinimumCostSkeletonDesign` with
the target sets and their exact additive cost. The experiments can be fixed
in advance and their number is unrestricted. Vertex costs are nonnegative
integers or `Fraction` values and default to one.

The complement of a maximum-weight independent set is a minimum-weight
vertex cover. The implementation finds the independent set by dynamic
programming over the elimination forest, then uses each color class of
the cover as a target. On a three-vertex path, intervening on both endpoints
in one experiment is optimal when the middle vertex costs more than the
two endpoints combined.
[Kocaoglu, Dimakis and Vishwanath, Theorem 2](https://proceedings.mlr.press/v70/kocaoglu17a/kocaoglu17a.pdf#page=5) ·
[OCS cost reduction](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/kocaoglu-et-al-2017-cost-optimal-graph-learning.md)

## Designing a proxy experiment for adjustment

`find_minimum_cost_proxy_adjustment(graph, interventions, outcomes, costs=..., allowed=..., max_states=100_000)`
takes a validated DAG or ADMG and disjoint treatment and outcome sets. The
outcome set must be nonempty. It drops irrelevant treatments using Rule 3,
restricts to the ancestors of the remaining query, and solves a protected
split-network cut with exact rational capacities. A `ProxyAdjustmentDesign`
gives `.intervention`, `.adjustment`, `.minimal_treatments`, and the exact
`.total_cost`. `None` denotes infeasibility under this criterion and the
allowed interventions. The positive integer `max_states`
bounds residual BFS vertex expansions. An invalid budget raises
`SeparatorDomainError` and exhaustion raises `SearchBudgetExceeded`.

Let $S$ be the outcomes and their ancestors after deleting the remaining
treatments. In the relevant ancestral graph before those deletions, let
$P$ be the external directed parents of $S$. Eligible adjustments are
ancestors of $S$ outside $S$, $P$, and the directed descendants of $P$,
all in that same graph.

Removing a vertex's first copy represents adjustment. Removing its second
copy represents intervention. The first copies of $S$ and $P$ are protected
terminals. Interventions can target any vertex of the relevant graph
outside $S$, subject to `allowed` when supplied. The protected second
copies of $S$ keep their mechanisms available to the adjustment formula.
Supply nonnegative integer or `Fraction` costs. An omitted cost defaults
to one.

The exact cost guarantee covers this protected cut problem. OCS proves the
split-network and moral-graph cut correspondence for supplied eligibility and
costs. CGA checks the solver against an independent moral-graph search on
four-vertex single-treatment cases and tests both eligibility restrictions
separately. [OCS proof and counterexamples](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/elahi-et-al-2024-fast-proxy-experiment-design.md) ·
[Regressions](../../tests/python/test_proxy_adjustment.py)

For example, on
`X → Y` with a bidirected edge and a lower cost at `Y`, the printed
cut can select `do(Y)`. The protected cut selects `do(X)` when allowed.
Figure 2(a) gives a working proxy experiment on `v1` for the joint effect
of `v2` and `v3` on `y`.
[Elahi et al., Figure 2 and §4](https://papers.nips.cc/paper/2024/file/5bd9fbb3a5a985f80c16ddd0ec1dfc43-Paper-Conference.pdf)
