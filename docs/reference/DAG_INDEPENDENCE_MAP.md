# DAG independence maps

`find_dag_independence_map_violation(reference, candidate)` checks whether
every graphical conditional independence of the candidate DAG also holds in
the reference DAG. Both inputs must be validated DAGs on the same labeled
vertices. Their vertex orders may differ. The function returns `None` when
the inclusion holds. A `DAGIndependenceMapViolation` gives a pair of vertices
that is d-separated in the candidate and d-connected in the reference under
the returned conditioning set.

For each vertex in the candidate's topological order, the procedure checks
separation from all preceding nonparents given the candidate parents. These
ordered local Markov statements suffice for graphical independence
containment. When a statement fails, the first d-connected vertex in that
set gives the singleton witness. Topological ties follow the candidate's
vertex order. The procedure decides the relation in Definition 2.2 and
Theorem 4.1 of Nandy, Hauser and Maathuis (2018) via the ordered local basis.
The OCS companion proves the paper's structural characterization and
links the ordered local Markov argument.
[Definition 2.2](https://arxiv.org/pdf/1507.02608v6#page=7) ·
[Theorem 4.1](https://arxiv.org/pdf/1507.02608v6#page=10) ·
[OCS companion](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/nandy-hauser-maathuis-2018-arges.md)

```python
from causal_graph_algorithms import DAG, find_dag_independence_map_violation

chain = DAG.from_text("X -> M -> Y")
collider = DAG.from_text("X -> M <- Y")

witness = find_dag_independence_map_violation(chain, collider)
assert witness is not None
assert (witness.left, witness.right, witness.conditioned_on) == ("X", "Y", ())

reverse = find_dag_independence_map_violation(collider, chain)
assert reverse is not None
assert reverse.conditioned_on == ("M",)
```
