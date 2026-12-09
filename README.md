# Causal Graph Algorithms

Given a causal graph, use CGA to check graphical separation, find covariates to adjust for, derive a symbolic formula for a treatment effect, or estimate it from data for supported designs. CGA implements published methods in Python and provides a C11 library for selected operations.

- [Quickstart](docs/QUICKSTART.md) follows one treatment effect through adjustment and identification with observational and experimental data.
- [Choose an algorithm](docs/CHOOSE_AN_ALGORITHM.md) matches your query, graph type, and available distributions to a Python function and explains its results.
- [Notation for causal graphs](https://github.com/snu-causality-lab/open-causal-science/tree/main/docs/notation) maps paper notation and assumptions to CGA contracts and Lean results.

## Install

CGA is in alpha and requires Python 3.11 or later. Clone or download the [source repository](https://github.com/snu-causality-lab/cga) and run the following from the root of your checkout.

```sh
python -m pip install .
```

For a published Python wheel, download the `.whl` from [GitHub Releases](https://github.com/snu-causality-lab/cga/releases) and install it with `python -m pip install path/to/downloaded.whl`. Match the version in the filename to its `v`-prefixed [source tag](https://github.com/snu-causality-lab/cga/tags) for that version's documentation.

[C11 build instructions, example, and API](docs/native.md)

## Find an adjustment set

Suppose `Z` is a common cause of treatment `X` and outcome `Y`. Ask which covariates to adjust for when estimating the effect of `X` on `Y`.

```python
from causal_graph_algorithms import AdjustmentSet, DAG, find_adjustment_set

graph = DAG.from_text("Z --> X --> Y; Z --> Y")
result = find_adjustment_set(graph, interventions="X", outcomes="Y")

assert isinstance(result, AdjustmentSet)
print(result.vertices)  # ('Z',)
```

In the [front-door example](docs/QUICKSTART.md#identify-the-effect-through-a-mediator), CGA derives a formula for a graph with no ordinary adjustment set.

## Algorithms and references

- [Graph operations](docs/reference/GRAPH_OPERATIONS.md)
- [Adjustment and separator search](docs/CHOOSE_AN_ALGORITHM.md#match-the-task)
- [Identification and recovery](docs/reference/PUBLISHED_IDENTIFICATION.md)
- [Estimation from data](docs/CHOOSE_AN_ALGORITHM.md#estimate-an-effect-from-data)

## Verification

The Python tests include [published examples and regression fixtures](tests/fixtures/papers/). The [Open Causal Science proof map](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/cga.md) identifies the corresponding Lean statements and replays.

Run the Python suite from the matching source checkout.

```sh
python -m pip install -e '.[test]'
python -m pytest
```

With Make and a C11 compiler that supports ASan and UBSan, `make test PYTHON=python` runs the Python suite, C contracts, differential checks, and sanitizer checks.

The [release guide](docs/RELEASING.md) covers versioning and running the Quickstart from an installed wheel.

Replay the [graph operation fixtures](docs/reference/GRAPH_OPERATIONS.md#compare-the-lean-graph-replays) or follow the OCS instructions for [m-separation examples](https://github.com/snu-causality-lab/open-causal-science/blob/fb92293741a2aac754c07193eb369d995d28745b/docs/cga.md#compare-the-m-separation-examples), [DAG d-separation](https://github.com/snu-causality-lab/open-causal-science/blob/fb92293741a2aac754c07193eb369d995d28745b/docs/cga.md#compare-the-dag-separation-queries), or the [mixed-graph arrival search](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/cga.md#compare-the-mixed-graph-arrival-search).

## License

Causal Graph Algorithms is available under the [MIT License](LICENSE).
