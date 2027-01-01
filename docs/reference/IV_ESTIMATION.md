# Instrumental variable methods

## A conditional instrument in a linear model

`linear_iv_sufficient_condition` checks a supplied instrument $Z$, treatment
$A$, outcome $Y$, and controls $W$ in a validated DAG or ADMG. A DAG can
include explicit unobserved common causes. The caller designates the observed
instrument, treatment, outcome, and controls.

1. $Z$ and every control are directed nondescendants of $A$.
2. $Z$ and $A$ are m-connected given $W$ in the supplied graph.
3. $Z$ and $Y$ are m-separated given $W$ after deleting the first edge of each
   directed path from $A$ to $Y$. Bidirected edges are retained.

These conditions specialize the sufficient direction of
[Henckel, Buttenschön and Maathuis (2024), Theorem 1](https://doi.org/10.1093/biomet/asad066).
In a compatible linear SEM, the edge deletion removes the total contribution
$\tau A$ from $Y$ while preserving $Z$ and $W$. Separation gives zero partial
covariance between $Z$ and $Y-\tau A$ given $W$. With a nonzero partial
covariance between $Z$ and $A$ and full-rank controls, population 2SLS identifies
the total effect $\tau$ per unit increase in $A$. First-stage strength depends
on the data-generating law. A false result means this sufficient check failed.

### 2SLS with linearmodels

Install `linearmodels` to run this example. The SCM sets `M = 2*A` and
`Y = 3*M + U + W`, so a one-unit intervention on `A` changes `Y` by six.
The table enumerates the equally weighted states of three independent
exogenous variables. Only `W`, `Z`, `A`, and `Y` enter the fit.

```python
from itertools import product
from math import isclose

import pandas as pd
from linearmodels.iv import IV2SLS

from causal_graph_algorithms import DAG
from causal_graph_algorithms.estimators import linear_iv_sufficient_condition

graph = DAG.from_text("W -> Z -> A -> M -> Y; W -> Y; U -> A; U -> Y")
assert linear_iv_sufficient_condition(
    graph, instrument="Z", treatment="A", outcome="Y", controls="W",
)

rows = []
for w, u, error in product((-1, 1), repeat=3):
    z = w + error
    a = z + u
    rows.append((w, z, a, 6 * a + u + w))

data = pd.DataFrame(rows, columns=["W", "Z", "A", "Y"])
fit = IV2SLS.from_formula("Y ~ 1 + W + [A ~ Z]", data).fit()
assert isclose(fit.params["A"], 6.0)
```

The bracketed formula specifies `A` as endogenous and `Z` as its excluded
instrument. [linearmodels formula syntax](https://bashtage.github.io/linearmodels/iv/examples/using-formulas.html)

## Sharp bounds for a binary instrumental law

`binary_iv_ate_bounds` takes two exact conditional tables, one each for
$Z=0$ and $Z=1$. Each table has rows $A=0,1$ and columns $Y=0,1$, and its
nonnegative `int` or `Fraction` cells sum to one. Divide sample counts by
their arm total to supply empirical proportions. The method treats the
tables as exact laws and returns an identification interval with `Fraction`
endpoints for $E[Y(1)-Y(0)]$.

The model assumes independence of the instrument and the potential treatment
and outcome responses, and exclusion of instrument effects on the outcome
outside those through treatment. Compliance is unrestricted. Both instrument
levels must be available. Each endpoint is attainable by a compatible law
of the binary response types. An `IncompatibleBinaryIVLawError` means that
the supplied laws violate at least one of the four binary instrumental
inequalities.

```python
from fractions import Fraction

from causal_graph_algorithms.estimators import binary_iv_ate_bounds

given_zero = ((Fraction(3, 4), Fraction(1, 4)), (0, 0))
given_one = ((0, 0), (Fraction(1, 4), Fraction(3, 4)))
assert binary_iv_ate_bounds(given_zero, given_one) == (Fraction(1, 2), Fraction(1, 2))
```

The lower endpoint uses [Balke and Pearl (1997), Equation (4)](https://ftp.cs.ucla.edu/pub/stat_ser/r199-jasa.pdf#page=3).
The upper endpoint uses the same formula after reflecting $Y$ to $1-Y$ and
negating the result. Equation (5) prints the upper-bound inequality in the
reverse direction. The [interval in Section 4.1](https://ftp.cs.ucla.edu/pub/stat_ser/r199-jasa.pdf#page=4) uses the intended direction.

Each left-arm state $(a,y)$ can be coupled with every right-arm state except
$(a,1-y)$, because a response type assigns a single outcome to each treatment.
The forbidden pairs form a matching. In the bipartite coupling problem, the
four singleton constraints in Equation (6) therefore suffice for feasibility.
The tests also reproduce the paper's Table 1 interval and compare against a
response-type enumeration for all arm table pairs with cell probabilities in
multiples of 1/3.
