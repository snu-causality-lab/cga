# Graphical reasoning on a causal PAG

## Conditional intervention invariance

`check_pag_intervention_invariance` takes a no-selection `CausalPAG` and sets of outcomes, intervention variables, and observed conditions. The outcomes must be disjoint from the other sets. Intervention variables may also be observed conditions.

Zhang's criterion checks definite m-connecting paths. For an intervention variable in the conditions, the path must start with a definitely visible outgoing arrow, with that variable removed from the conditions during the check. For an intervention variable outside the conditions that is a possible ancestor of them, every definite path must be blocked. For any other intervention variable, a definite connecting path must start with an arrowhead at that variable. [Definition 4 and Theorems 24 and 30](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=24)

`result.entailed` reports whether the graph entails invariance in the sense of the paper's Definition 25. On failure, `violated_clause` and `connecting_path` give one witness. This test uses the graphical consequences of Proposition 18. A particular compatible distribution can exhibit additional invariance. [Proposition 18 and footnote 18](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=20)

## Do-calculus rules on a PAG

`check_pag_do_calculus_rule` checks the antecedent of one of Zhang's rules. Its arguments correspond to outcomes $Y$, variables $X$ whose actions or observations the rule changes, conditions $W$, and baseline actions $U$. The four sets must be disjoint. The result provides the manipulated graph and, when the rule does not apply, a possibly m-connecting path. Rule 3 computes possible ancestry in the graph after upper manipulation at $U$. [Theorem 17](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=17)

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
assert exchange.possibly_connecting_path == ("X", "Y", "Z", "W")
```

In Figure 5, $X,Y,Z,W$ is a possibly m-connecting path given $\{Y,Z\}$. Its interior triples have indefinite status, so the path blocks the Rule 2 test while the invariance criterion holds. Figures 4 and 9–10 exercise the three invariance clauses and visible and invisible arrows. [Paper example](https://www.jmlr.org/papers/volume9/zhang08a/zhang08a.pdf#page=11) · [Regressions and independent MAG-class comparison](../../tests/python/test_pag_reasoning.py)

Path search can grow exponentially. Both checks raise `SearchBudgetExceeded` if `max_path_extensions` is exhausted before a result.
