# LSAS selection with an exact independence oracle

`find_lsas_adjustment(observed, *, treatment, outcome, independent)` evaluates
the local sufficient rules from Li et al., *Local Learning for Covariate
Selection in Nonparametric Causal Effect Estimation with Latent Variables*
(NeurIPS 2025). CGA tests R2(i) without a witness and includes the empty
adjustment set in R1. The [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/b43a0e8a35b1c044b18cd843b9771915-Paper-Conference.pdf) and the [reproduction fixture](../../tests/fixtures/papers/li_2025_lsas.json) give the source and the corrected cases.

Use this operation with an exact observational conditional independence (CI)
oracle. It derives Markov blankets by full conditioning. The paper's
finite-sample blanket discovery and CI-query bounds concern a separate
procedure.

## Assumptions and inputs

`observed` is an ordered sequence of unique nonempty strings including the
distinct `treatment` X and `outcome` Y. Its order determines deterministic tie
breaking and is copied before oracle calls. All other observed variables are
available pretreatment covariates.

The callable `independent(left, right, given)` accepts two distinct labels and a
`frozenset[str]` disjoint from those labels. Return the built-in `bool`, with
`True` for conditional independence. The implementation memoizes symmetric
queries. Exceptions raised by the callable propagate. A non-boolean answer
raises `LSASOracleError`; malformed inputs raise `LSASDomainError` before any
oracle calls. An arbitrary callable's global consistency is not tested.

The causal interpretation requires an exact CI oracle for an observational
distribution Markov and faithful to the paper's acyclic latent-variable model,
without selection bias. Y must not be an ancestor of X. Every remaining observed
variable must be a nondescendant of both X and Y. The caller is responsible for
these causal assumptions.

For v in {X,Y}, the blanket is derived as

```text
MB(v) = {u in observed \ {v}: not independent(v, u, observed \ {v,u})}.
```

## Rules and result meanings

The positive-result guarantee follows from the adjustment-validity part of R1
and the zero-effect part of R2 in
[Entner, Hoyer and Spirtes (2013), Theorem 2](https://proceedings.mlr.press/v31/entner13a.pdf),
under the assumptions above. Every local witness/set pair is also an eligible
pair for those global rules, with identical CI premises. Restricting the search
can omit a valid conclusion but cannot invalidate a conclusion that satisfies
the rule. This argument does not require LSAS's locality or completeness proof.
Separating R2(i)'s quantifier restores the original EHS rule. This guarantee is
about graphical adjustment validity or absence of causal influence, not a
nonzero marginal ATE or the reliability of finite-sample CI tests.

First enumerate Z subsets of MB(Y) minus X by increasing size, including zero.
If X and Y are independent given Z, return `LSASZeroEffect` with rule `R2(i)`
and no witness. This search runs independently of whether MB(X) has any witness.

Then visit S in MB(X) minus Y in observed order. For each S, enumerate Z subsets
of MB(Y) minus {X,S}, again by increasing size including zero:

- R1: S and Y are dependent given Z and independent given Z union {X}.
  Return `LSASAdjustmentSet` with this adjustment and witness S.
- R2(ii): S and X are dependent given Z and S and Y are independent given Z.
  Return `LSASZeroEffect` with this conditioning set and witness S.

The first matching rule returns. If none matches, identification and adjustment
validity remain open. All result records are immutable and retain `observed`,
`treatment`, and `outcome`.

| Result | Additional fields | Meaning under the assumptions |
| --- | --- | --- |
| `LSASAdjustmentSet` | `adjustment`, `witness`, `rule="R1"`, `status="adjustment"` | A valid adjustment set; the tuple `()` is a successful empty set |
| `LSASZeroEffect` | `conditioning`, `witness`, `rule`, `status="zero"` | X has no causal influence on Y; `conditioning` records a rule premise, not a claim about all adjustment sets |
| `LSASUnresolved` | `reason="no_rule_applies"`, `status="unknown"` | None of these local sufficient rules applies |

An R1 result does not assert a nonzero numerical average effect: valid adjustment
can yield zero through cancellation. The function returns one rule witness, not
all adjustment sets, and makes no minimum-cardinality or variance-optimality
promise. There is no search cap; subset search is exponential in blanket size.

Evaluating or estimating the adjustment functional at particular treatment
values additionally requires suitable support and positivity.

## Small example

```python
from causal_graph_algorithms import DAG, find_lsas_adjustment, m_separated

graph = DAG.from_text("S -> X -> Y")
result = find_lsas_adjustment(
    graph.topology.nodes,
    treatment="X",
    outcome="Y",
    independent=lambda left, right, given: m_separated(graph, left, right, given),
)
assert result.status == "adjustment"
assert result.adjustment == ()
```

The example uses graph separation to supply the exact oracle.

## Evidence

[Theorem 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/b43a0e8a35b1c044b18cd843b9771915-Paper-Conference.pdf#page=6) and [Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/b43a0e8a35b1c044b18cd843b9771915-Paper-Conference.pdf#page=7) require a witness for
both R2 alternatives. With isolated X and W → Y, that loop has no witness.
The [released code](https://github.com/zhengli0060/LSAS_NeurIPS_2025/blob/213c04d69136f171c8fb6c8323bf8e205e4c1d3a/LSAS.py#L174-L216) returns zero in this case.
For S → X → Y, the printed R1 accepts the empty set, but the released
R1 loop starts at size one. CGA returns an empty adjustment set. See the
[OCS comparison](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/li-et-al-2025-lsas.md).

The [source fixtures](../../tests/fixtures/papers/li_2025_lsas.json) preserve paper,
upstream-code, and corrected outcomes separately. The
[contract tests](../../tests/python/test_lsas_selection.py) cover isolated X,
empty and nonempty adjustment, the D.4 proof example, unresolved outcomes,
strict oracle outputs, malformed inputs, immutability and query disjointness.

An [independent oracle](../../tests/python/lsas_oracles.py) expands bidirected edges
into latent common parents and tests separation by ancestral moralization. In
fixed-order three- and four-observed-node pretreatment ADMG universes, tests
check each returned adjustment by separation after deleting outgoing X edges,
and each zero result by absence of a directed X-to-Y path. The universe has
64 and 4,096 graphs respectively, including bows. It is not an exhaustive
test over all labelled four-node topological orders and does not prove general
completeness. These tests import no production separation or traversal helpers.

A separate four-observed-variable Gaussian example supplies its CI answers by
exact rational Schur complements of an analytically derived covariance matrix.
The selected adjustment {Z} gives coefficient 1, equal to the direct intervention
coefficient, while the unadjusted coefficient is 5/4. All 24 pairwise CI queries
agree with the independently constructed latent DAG. This separates one numeric
CI/causal-effect check from the traversal used in the graph-universe tests.

The earlier paper review's much larger census concerns the separately implemented
rules; it is not counted as execution evidence for this library function. The
pinned upstream implementation's failure is retained external reproduction
evidence, not recomputed by the package test suite.
