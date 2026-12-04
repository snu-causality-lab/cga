# Interventional essential graphs

`dag_interventional_essential_graph(graph, targets)` constructs the
essential graph of a known DAG for a family of known perfect
intervention targets. A directed edge has the same orientation in
every DAG in the interventional Markov equivalence class. An
undirected edge can take both orientations across the class.
The result is a `PDAG` in the input's vertex order.
[Hauser and Bühlmann (2012), Definition 14 and Algorithm 1](https://www.jmlr.org/papers/volume13/hauser12a/hauser12a.pdf)

Each regime is a vertex label or an iterable of labels. Use `()` for
an observational regime. Provide a nonempty family in which every
vertex is untouched in at least one regime. For example, two
different singleton targets on a DAG with at least two vertices form
a conservative family without an observational regime. The
statistical interpretation in Theorem 10 uses positive densities.
Unsupported graph views and nonconservative families raise
`MarkovEquivalenceDomainError`. Unknown target labels raise
`GraphValidationError`.

```python
from causal_graph_algorithms import DAG, Mark, dag_interventional_essential_graph

dag = DAG.from_text("B -> A; B -> C; C -> D")
essential = dag_interventional_essential_graph(dag, [(), "B"])
assert essential.topology.edge("C", "D") == (Mark.TAIL, Mark.ARROW)
```

Algorithm 1 starts with the input DAG. An arrow whose endpoints are
split by some regime is permanently protected. Each other arrow
becomes an undirected edge if it lacks one of the four structural
protections in Definition 14. Each replacement uses the current
graph. The algorithm stops when every remaining arrow is protected.
Use [interventional equivalence](EXPERIMENTAL_DESIGN.md#comparing-interventional-equivalence-of-dags)
to compare two given DAGs under the same targets.

The [paper fixture](../../tests/fixtures/papers/hauser_buhlmann_2012_essential_graph.json)
contains the three Figure 2 DAGs, the Figure 3 essential graph for
the observational regime and intervention on vertex 4, and the
linear chain cases in §3.4. The
[tests](../../tests/python/test_interventional_essential_graph.py)
also group all 543 four-vertex DAGs by the skeletons and unshielded
colliders of their intervention graphs for 18 conservative families.
The intersection of the directed edges in each group determines the
expected result.
