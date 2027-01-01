# Graphical reasoning on a causal PAG

## Conditional intervention invariance

`check_pag_intervention_invariance` takes a no-selection `CausalPAG` and sets of outcomes, intervention variables, and observed conditions. The outcomes must be disjoint from the other sets. Intervention variables may also be observed conditions.

With `outcomes` $Y$, `interventions` $X$, and `conditioned_on` $Z$, the
invariance is $P(y\mid\operatorname{do}(x),z)=P(y\mid z)$ where both
conditionals are defined and $x$ and $z$ agree on $X\cap Z$.

Zhang's criterion checks definite m-connecting paths. For an intervention variable in the conditions, the path must start with a definitely visible outgoing arrow, with that variable removed from the conditions during the check. For an intervention variable outside the conditions that is a possible ancestor of them, every definite path must be blocked. For any other intervention variable, a definite connecting path must start with an arrowhead at that variable. [Definition 4](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=10) · [Theorem 24](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=22) · [Theorem 30](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=24)

`result.entailed` reports whether the graph entails invariance in the sense of the paper's [Definition 25](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=23). On failure, `violated_clause` and `connecting_path` give one witness. This test uses the graphical consequences of Proposition 18. A particular compatible distribution can exhibit additional invariance. [Proposition 18 and footnote 18](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=20)

## Do-calculus rules on a PAG

`check_pag_do_calculus_rule` takes a no-selection `CausalPAG` and `rule=1`, `2`, or `3`. Pass `outcomes` for $Y$, `interventions` for the variables $X$ whose actions or observations the rule changes, `conditioned_on` for $W$, and `baseline_interventions` for the fixed actions $U$. These four sets must be pairwise disjoint. Rule 3 computes possible ancestry in the graph after upper manipulation at $U$.

`result.applicable` reports whether the graphical antecedent holds. `result.manipulated_graph` gives the graph used in the test, and a nonempty `result.possibly_connecting_path` gives a path that blocks the rule. [Theorem 17](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=17)

On supported conditioning events, the three rules give these equalities.

| Rule | Conclusion |
| --- | --- |
| 1 | $P(y\mid\operatorname{do}(u),x,w)=P(y\mid\operatorname{do}(u),w)$ |
| 2 | $P(y\mid\operatorname{do}(u),\operatorname{do}(x),w)=P(y\mid\operatorname{do}(u),x,w)$ |
| 3 | $P(y\mid\operatorname{do}(u),\operatorname{do}(x),w)=P(y\mid\operatorname{do}(u),w)$ |

`manipulate_pag` applies lower manipulation followed by upper manipulation. For a lower target, it deletes a definitely visible outgoing arrow and changes an invisible outgoing arrow to a bidirected edge. Upper manipulation deletes edges having an arrowhead at an upper target. The result is raw endpoint-marked topology. [Definition 15](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=16)

```python
from causal_graph_algorithms import (
    CausalPAG,
    MaximalAncestralGraph,
    check_pag_do_calculus_rule,
    check_pag_intervention_invariance,
)

pag = CausalPAG.from_mag(
    MaximalAncestralGraph.from_text("X <-> Y; X -> Z; Y -> Z; Y -> W; Z -> W")
)
assert check_pag_intervention_invariance(
    pag, outcomes="W", interventions="X", conditioned_on=("Y", "Z")
).entailed
exchange = check_pag_do_calculus_rule(
    pag, rule=2, outcomes="W", interventions="X", conditioned_on=("Y", "Z")
)
assert not exchange.applicable
assert exchange.possibly_connecting_path == ("X", "Y", "Z", "W")
```

In Figure 5, $X,Y,Z,W$ is a possibly m-connecting path given $\{Y,Z\}$. Its indefinite interior triples block the Rule 2 test for $P(w\mid\operatorname{do}(x),y,z)=P(w\mid x,y,z)$. The invariance criterion still establishes this equality. The regressions also exercise all three invariance clauses and test Rule 3 with a nonempty `baseline_interventions` set. [Paper example](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=11) · [Regressions and independent MAG-class comparison](../../tests/python/test_pag_reasoning.py)

Path search can grow exponentially. Both checks raise `SearchBudgetExceeded` if `max_path_extensions` is exhausted before a result.
