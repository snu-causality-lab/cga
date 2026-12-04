# Full-law recovery with binary response indicators

`nabi_full_law` implements the full-law route of
[Nabi, Bhattacharya and Shpitser (2020), §§5–6](https://proceedings.mlr.press/v119/nabi20a.html).
It takes a [`MissingnessGraph`](MISSINGNESS.md), finite alphabets with at least
two states per substantive vertex, and one binary value per response indicator. A
`NabiFullLawFormula` gives the joint mass of the substantive variables and
that response pattern. `NabiFullLawObstruction` gives a colluding path for each
affected variable and concerns full-law identification under the graph alone.
Some target marginals can still be identifiable.

```python
from fractions import Fraction
from causal_graph_algorithms import DAG, MissingnessGraph, NabiFullLawFormula, nabi_full_law

graph = MissingnessGraph(DAG.from_text("X; RX"), {"X": "RX"})
result = nabi_full_law(graph, state_spaces={"X": ("a", "b")}, responses={"RX": 0})
assert isinstance(result, NabiFullLawFormula)
observed = {("a",): Fraction(1, 4), ("b",): Fraction(1, 4), (None,): Fraction(1, 2)}
assert result.variables == ("X",)
assert result.evaluate(observed, ("a",)) == Fraction(1, 4)
```

Use `R=1` for an observed proxy and `R=0` for a missing one. The exact evaluator
takes a normalized table of rational masses, with columns in `result.variables`
order and `None` for a missing value. It derives the response pattern from the
missing entries. Fully observed columns always have values. Each probability
leaf in `result.formula` uses proxy values only when their indicators are one.
The formula's free indices give the substantive cell at which to evaluate it.

The model assumes response positivity and the conditional independences
entailed by the supplied graph. The evaluator checks that each response
pattern has exactly the proxy support obtained by masking the positive
complete cases. Within each always-observed stratum, the complete-case support
of the partially observed columns must be Cartesian. Zero probability is
allowed for whole strata or for column levels outside a stratum's support.
This support domain lets the coordinatewise ICIN statements remove all missing
arguments of a pattern interaction. A malformed table or unsupported
support raises `MissingDataSupportError`. Graph compatibility remains a
model assumption.

The absence of colluding paths implies itemwise conditionally independent
nonresponse by Lemma 2. The expression uses the multiplicative form of
[Sadinle and Reiter (2017), Theorem 1](https://doi.org/10.1093/biomet/asw063)
to evaluate the identified full law. Write $f_S(x_{-S})$ for the observable
mass with precisely the variables in $S$ missing. Set $h_\varnothing=f_\varnothing$.
For nonempty $S$, define

$$
h_S(x_{-S})=
\frac{f_S(x_{-S})}
{\sum_{x_S}\prod_{T\subsetneq S}h_T(x_{-T})}.
$$

The joint mass at pattern $S$ is $\prod_{T\subseteq S}h_T(x_{-T})$.
Inside the sums, unsupported completed cells contribute zero. Subsets are
shared across the expression. The `max_patterns` parameter bounds the
number of possible response patterns, and exceeding it raises
`MissingDataBudgetExceeded`. Summing over substantive alphabets and
expanding the expression for display have their own costs.

The [paper fixture](../../tests/fixtures/papers/nabi_2020_missing_data_full_law.json)
records Figure 2(b). The [tests](../../tests/python/test_nabi_full_law.py)
recover each cell of an independently evaluated SCM on Scenario 3.
Adding the dashed bidirected edge of Scenario 4 returns colluding paths.
