# Covariate adjustment with DoubleML

This example estimates the average treatment effect of a binary treatment,
$E[Y(1)-Y(0)]$. CGA finds a valid adjustment set in the supplied DAG.
`DoubleMLIRM(score="ATE")` uses that set to fit the outcome regressions and
propensity score on training folds, then evaluates the orthogonal score on
held-out observations. This is the interactive-regression ATE of
[Chernozhukov et al. (2018), Section 5.1](https://arxiv.org/abs/1608.00060).

Install CGA from the checkout and add DoubleML to the example environment.
The version below is used for the example. Its dependencies include NumPy,
pandas, and scikit-learn.

```sh
python -m pip install . "doubleml==0.11.4"
```

## Example

In `Z → A → Y, Z → Y`, observed `Z` is a common cause of treatment and
outcome. The simulated data are independent draws with $Z$ uniform on
$[-1,1]$. The treatment probability is $\operatorname{logit}^{-1}(1.5Z)$,
which lies between approximately 0.18 and 0.82. The individual treatment
effect is $2+0.6Z$, so the population ATE is exactly 2.

```python
import numpy as np
import pandas as pd
from doubleml import DoubleMLData, DoubleMLIRM
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold

from causal_graph_algorithms import DAG, find_adjustment_set

graph = DAG.from_text("Z --> A; Z --> Y; A --> Y")
adjustment = find_adjustment_set(graph, interventions="A", outcomes="Y")
assert adjustment.vertices == ("Z",)

rng = np.random.default_rng(411)
n = 600
z = rng.uniform(-1, 1, size=n)
propensity = 1 / (1 + np.exp(-1.5 * z))
a = rng.binomial(1, propensity)
y = 0.5 + 0.9 * z + (2 + 0.6 * z) * a + rng.normal(size=n)
frame = pd.DataFrame({"Z": z, "A": a, "Y": y})

data = DoubleMLData(frame, y_col="Y", d_cols="A", x_cols=list(adjustment.vertices))
folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=411).split(frame, a))
model = DoubleMLIRM(
    data, ml_g=LinearRegression(), ml_m=LogisticRegression(),
    score="ATE", n_folds=3, draw_sample_splitting=False,
)
model.set_sample_splitting(folds).fit(n_jobs_cv=1)

estimate = float(model.coef[0])
standard_error = float(model.se[0])
lower, upper = model.confint(level=0.95).loc["A"]
print(f"ATE {estimate:.3f}, SE {standard_error:.3f}, 95% CI [{lower:.3f}, {upper:.3f}]")
```

The causal interpretation relies on the supplied graph, consistency, and
population overlap. For an application, assess overlap on the adjustment
variables and check that the sampling design and nuisance fits support the
chosen inference. The example reports DoubleML's asymptotic interval for
independent observations. See the [DoubleML implementation paper](https://www.jmlr.org/papers/v23/21-0862.html)
and its [IRM API](https://docs.doubleml.org/stable/api/generated/doubleml.irm.DoubleMLIRM.html)
for the score and inference interface.
