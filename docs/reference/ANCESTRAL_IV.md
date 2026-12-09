# Ancestral instrument search in DAGs

`find_ancestral_instrument` takes a DAG, a direct arrow that is the target of
the query, and a candidate instrument. It searches for a graphical ancestral
instrument as in Theorem 4.3 of van der Zander, Textor and Liśkiewicz (2015).
Include latent vertices in the DAG and list only observed vertices in
`measured`. The default treats every vertex as measured. The treatment,
outcome and instrument must be distinct measured vertices.
[Definitions 3.2–3.3 and Theorem 4.3](https://ijcai.org/proceedings/2015/457)

```python
from causal_graph_algorithms import DAG, find_ancestral_instrument

graph = DAG.from_text("W -> Z; W -> U; U -> X; U -> Y; Z -> X; X -> Y")
result = find_ancestral_instrument(
    graph, treatment="X", outcome="Y", instrument="Z", measured=("W", "Z", "X", "Y")
)
assert result is not None
assert result.conditioning == ("W",)
```

The example is Figure 1(B), with latent `U`. The search removes only the
target arrow `X -> Y`, finds the nearest separator from `Y` toward `Z`, and
checks that `X` and `Z` remain d-connected given that separator. The covariates
are measured non-descendants of `Y` and ancestors of `Y` or `Z` in the cut
graph. The implementation uses the outcome-side boundary search underlying
the 2020 procedure, so the conditioning tuple can include a measured parent
of the outcome even when the empty set is valid.
[Figure 1 and §4](https://ijcai.org/proceedings/2015/0457.pdf) ·
[2020 nearest-separator procedure](https://proceedings.mlr.press/v115/van-der-zander20a/van-der-zander20a.pdf#page=7) ·
[OCS proof companion](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/van-der-zander-textor-liskiewicz-2015-conditional-instruments.md)

The return value is an `AncestralInstrument` with the variables and a
conditioning tuple in graph order. A `None` result rules out a graphical
ancestral instrument for the supplied candidate. Other candidates can be
queried individually. Invalid graphs or variable roles raise
`AncestralInstrumentDomainError`. Estimating the direct coefficient uses a
compatible linear SEM and statistical relevance, such as a nonzero partial
covariance between instrument and treatment given the returned covariates.
[Conditional instrument assumptions](https://ijcai.org/proceedings/2015/0457.pdf#page=2)
