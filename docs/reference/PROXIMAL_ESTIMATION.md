# Finite proximal outcome bridges

`proximal_graph_conditions_hold` checks sufficient conditions for a supplied
pair of proxies in a full DAG with explicit latent vertices. The caller
supplies treatment $A$, outcome $Y$, treatment proxy $Z$, outcome proxy $W$,
latent confounders $U$, and optional measured baseline covariates $X$. The
function checks that $U$ and $X$ are nondescendants of $A$ and applies three
separation tests.

- $Z$ and $Y$ are d-separated given $(A,U,X)$.
- $W$ and $(A,Z)$ are d-separated given $(U,X)$.
- $A$ and $Y$ are d-separated given $(U,X)$ after removing arrows out of $A$.

The first two tests imply the proxy independences in the causal DAG model.
The third is a sufficient back-door condition for exchangeability given
$(U,X)$. The caller supplies the causal model and the support and completeness
assumptions needed by the identification argument. A false result means that
these sufficient graphical checks did not pass.
[Mastouri et al. (2021), §2.1](https://proceedings.mlr.press/v139/mastouri21a/mastouri21a.pdf)
· [Pearl (1995), §3.1](https://ftp.cs.ucla.edu/pub/stat_ser/R218-B.pdf)

## Evaluate the outcome bridge

`proximal_mean_from_tables` evaluates a finite outcome bridge at one treatment
level $a$. Supply the matrix $K_{zw}=P(W=w\mid A=a,Z=z)$, the vector
$m_z=E[Y\mid A=a,Z=z]$, and the column-aligned marginal $p_w=P(W=w)$.
Include one row for each supported $z$ at treatment $a$. With baseline
covariates, condition all three inputs on the same stratum and average the
stratum means with $P(X=x)$ for a population mean.

The function returns $p^\top h$ where $Kh=m$, using exact integer or
`Fraction` inputs. Negative outcome means are allowed. Each probability
vector must sum exactly to one. An outcome proxy level with zero marginal
mass must also have zero conditional mass. In the square invertible case,
this is the mean version of the matrix formula in Miao et al., Eq. (5).
[Miao, Geng, and Tchetgen Tchetgen (2018), §2–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7746017/)

Rectangular and rank-deficient matrices are also accepted. Row reduction
checks consistency of $Kh=m$ and whether $p^\top$ lies in the row span of
$K$. In that case $p^\top h$ is the same for every solution. An inconsistent
system or a mean that varies across solutions raises `ProximalBridgeError`.
This calculation concerns the supplied equations. A causal interpretation of
the returned mean depends on the proximal identification assumptions.
[Zhang et al. (2023), Proposition 2.3](https://arxiv.org/abs/2303.10134v4)

## Example

Let $U$ be a fair bit. Given $U$, draw $A,Z,W$ independently with probabilities
$P(A=1\mid U=u)=P(W=1\mid U=u)=(1+2u)/4$ and
$P(Z=1\mid U=u)=(1+u)/4$. Set $Y=2A+3U$. At $A=1$, the two rows below are
the conditional distributions of $W$ for $Z=0,1$ in that order.

```python
from fractions import Fraction as Q

from causal_graph_algorithms import DAG
from causal_graph_algorithms.estimators import (
    proximal_graph_conditions_hold,
    proximal_mean_from_tables,
)

graph = DAG.from_text("U --> A; U --> Y; U --> Z; U --> W; A --> Y")
assert proximal_graph_conditions_hold(
    graph, treatment="A", outcome="Y", treatment_proxy="Z", outcome_proxy="W",
    latent_confounders="U",
)

conditional_w = ((Q(5, 12), Q(7, 12)), (Q(9, 28), Q(19, 28)))
conditional_means = (Q(4), Q(32, 7))
marginal_w = (Q(1, 2), Q(1, 2))
assert proximal_mean_from_tables(conditional_w, conditional_means, marginal_w) == Q(7, 2)
```

Replacing the treatment equation with $A=1$ gives $Y=2+3U$ and mean $7/2$.
The [regression tests](../../tests/python/test_proximal_estimator.py) build
the conditional tables by enumerating the SCM and check both treatment levels.
