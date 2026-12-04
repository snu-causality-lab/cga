# Counting and sampling DAGs from a CPDAG

`count_cpdag_dags(graph)` returns the exact number of DAGs in a validated
`CPDAG`. `sample_cpdag_dag(graph, rng=None)` returns one uniform DAG
representative. Pass a seeded `random.Random` for reproducibility or leave
`rng` unset to use system randomness. Both operations use the full
observational equivalence class. See [IDA](IDA.md) for parent-set queries.

```python
from random import Random
from causal_graph_algorithms import CPDAG, DAG, count_cpdag_dags, sample_cpdag_dag

graph = CPDAG.from_dag(DAG.from_text("A -> B -> C; D -> E"))
assert count_cpdag_dags(graph) == 6
sample = sample_cpdag_dag(graph, rng=Random(23))
assert CPDAG.from_dag(sample).topology == graph.topology
```

The implementation follows Wienöbst, Bannach, and Liśkiewicz, Algorithms
1 and 4–6. Counts multiply across undirected chain components. For each
connected subproblem, a rooted clique tree determines forbidden clique
prefixes. Maximum-cardinality search computes the remaining components,
and the exact integer weights partition the orientations by their first
clique. Sampling picks one integer rank and divides it among those blocks,
their clique permutations, and the recursive components. Directed edges
in the input remain fixed. [JMLR 2023](https://www.jmlr.org/papers/v24/22-0495.html)

The tests check all ranks in the paper's 54-orientation Example 4, the
disconnected-component product, and literal edge orientations on four
vertices. [Tests](../../tests/python/test_cpdag_sampling.py)
