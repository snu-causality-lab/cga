# Identification in linear structural equation models

A directed edge `u → v` allows a structural coefficient for `u` in the equation for `v`. A bidirected edge allows covariance between the two error terms. The model assumes that $I-\Lambda$ is invertible for the directed coefficient matrix $\Lambda$ and that the error covariance matrix is positive definite. Both routines use the graph to characterize the map from these parameters to the population covariance matrix.

## Check global identifiability

`find_global_identifiability_obstruction(graph)` implements the graph condition in Theorem 2 of Drton, Foygel and Sullivant for acyclic directed mixed graphs, including bows. It returns `None` when the covariance parametrization is globally injective. Otherwise, the result gives an induced vertex set, a directed spanning tree converging to its root, and a bidirected spanning tree on the same set. The search uses the reachable closure of each vertex. [Annals of Statistics 2011](https://doi.org/10.1214/10-AOS859) · [OCS graph equivalence and paper figures](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/drton-foygel-sullivant-2011-global-identifiability.md)

## Classify a graph with half-treks

`classify_half_trek(graph)` uses the original half-trek criterion on directed mixed graphs, including directed cycles. It returns one of three results.

- `HalfTrekIdentifiable` gives the order and half-trek paths for Algorithm 1. Under Theorem 1, the model's parameters are recoverable by rational functions of the covariance matrix outside an algebraic exceptional set.
- `HalfTrekInfiniteToOne` gives the maximum flow and a cut smaller than the number of directed edges in the network of Theorem 8. Theorem 2 then gives generically infinitely many parameters with the same covariance.
- `HalfTrekInconclusive` gives the completed steps and the remaining vertices. A full flow in the second network leaves the outcome open when the first test stops.

The right side of each returned half-trek is the directed part of its path, including its terminal parent. If that path starts at a different vertex from its source, the source has a bidirected edge to the start of the right side. [Annals of Statistics 2012, §6](https://doi.org/10.1214/12-AOS1012) · [OCS half-trek witnesses and flow tests](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/foygel-et-al-2012-half-trek-criterion.md)

## Compare the two conclusions on an IV graph

In the example below, treatment `X` and outcome `Y` share an error covariance. The graph gives a global obstruction at `Y`. The half-trek from instrument `Z` to `X` supports generic recovery of the coefficient on `X → Y`.

```python
from causal_graph_algorithms import (
    DirectedBidirectedGraph,
    HalfTrekIdentifiable,
    classify_half_trek,
    find_global_identifiability_obstruction,
)

graph = DirectedBidirectedGraph.from_text("Z --> X --> Y; X <-> Y")
obstruction = find_global_identifiability_obstruction(graph)
assert obstruction is not None
assert obstruction.root == "Y"
assert set(obstruction.vertices) == {"X", "Y"}

result = classify_half_trek(graph)
assert isinstance(result, HalfTrekIdentifiable)
step = next(step for step in result.steps if step.vertex == "Y")
assert [(path.source, path.right_side) for path in step.half_treks] == [("Z", ("Z", "X"))]
```
