# Front-door plug-in estimator

`estimate_frontdoor_mean` computes one intervention mean from a sample
and a supplied set of front-door mediators. Treatment and mediator levels
are discrete. The outcome can be real valued. For treatment $A$, joint
mediator profile $M$, and outcome $Y$, the estimator uses

$$
\widehat{\mu}(a)=\sum_m \widehat P(M=m\mid A=a)
  \sum_b \widehat P(A=b)\,\widehat E[Y\mid A=b,M=m].
$$

The probabilities are relative frequencies and the conditional expectations
are cell means. This is the mean of the front-door functional in
[Pearl (1995), Theorem 2 and Eq. (9)](https://ftp.cs.ucla.edu/pub/stat_ser/R218-B.pdf#page=8).

The caller assumes a causal graph in which the chosen mediators intercept
all directed treatment–outcome paths, have no open back-door paths from the
treatment, and have their back-door paths to the outcome blocked by the
treatment. The causal interpretation also requires population support for
the conditional means in the formula. The estimator checks the supplied
sample and evaluates the formula for a single intervention level.

## Example

In the graph `A → M → Y, A ↔ Y`, a latent binary `U` causes both `A` and
`Y`. Let `E_A` and `E_M` be independent uniform draws from `{0, 1, 2, 3}`
and let `U` be independent and uniform on `{0, 1}`. The table below contains
one row per exogenous state, so its frequencies coincide with the
observational law of this SCM.

```python
from itertools import product

from causal_graph_algorithms.estimators import estimate_frontdoor_mean

data = {"A": [], "M": [], "Y": []}
for u, e_a, e_m in product(range(2), range(4), range(4)):
    a = int(e_a < 1 + 2 * u)
    m = int(e_m < 1 + 2 * a)
    data["A"].append(a)
    data["M"].append(m)
    data["Y"].append(3 * m + 2 * u)

mu0 = estimate_frontdoor_mean(data, treatment="A", mediators="M", outcome="Y", intervention=0)
mu1 = estimate_frontdoor_mean(data, treatment="A", mediators="M", outcome="Y", intervention=1)
assert (mu0, mu1) == (1.75, 3.25)
```

Direct intervention replaces the treatment equation with `A = a`. Averaging
the resulting outcome over `U` and `E_M` gives the same means. The crude
observed means in the two treatment groups are `1.25` and `3.75`.

## Inputs and support

- `data` maps column names to aligned, nonempty iterables. The selected
  treatment, mediator, and outcome columns must have distinct names.
- `mediators` accepts a single column name or a nonempty iterable of column
  names. Multiple mediators are grouped as joint profiles.
- Treatment and mediator levels are strings or finite real numbers used as
  categories. Outcome values are finite real numbers representable as Python
  floats. Missing columns, uneven column lengths, and invalid values raise
  `ValueError`.
- `FrontdoorSupportError` means that the requested treatment level is absent
  or that a mediator profile observed at that level has no outcome observations
  at another observed treatment level. Every such cell has a positive weight
  in the plug-in formula. Profiles absent from the target level have zero
  outer weight.

The computation combines counts and float-converted outcomes using exact
ratios before returning the point estimate as a float. The
[regression tests](../../tests/python/test_frontdoor_estimator.py) check
direct interventions, joint mediator profiles, and empirical support failures.
