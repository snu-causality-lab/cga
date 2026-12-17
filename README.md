# Causal Graph Algorithms

CGA is a Python library for causal discovery and inference. Use it to check graphical separation, learn graph structure from conditional-independence decisions, find an adjustment set, or derive a formula for a causal effect. It also includes estimators for supported designs and a [C11 library](docs/native.md) for selected graph operations.

## Install

CGA is in alpha. With Python 3.11 or later available as `python3`, run the following in a macOS or Linux shell to try the examples from source.

```sh
git clone https://github.com/snu-causality-lab/cga.git
cd cga
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

To install a published version, download its wheel (`.whl`) from [GitHub Releases](https://github.com/snu-causality-lab/cga/releases) and run `python -m pip install path/to/downloaded.whl`. Use the documentation at the corresponding [release tag](https://github.com/snu-causality-lab/cga/tags).

## Find an adjustment set

Suppose `Z` affects both treatment `X` and outcome `Y`. Run this example in the same shell to find the adjustment set for the effect of `X` on `Y`.

```sh
python - <<'PY'
from causal_graph_algorithms import AdjustmentSet, DAG, find_adjustment_set

graph = DAG.from_text("Z --> X --> Y; Z --> Y")
result = find_adjustment_set(graph, interventions="X", outcomes="Y")
assert isinstance(result, AdjustmentSet)
print(result.vertices)
PY
```

The output is `('Z',)`. Continue with the [Quickstart](docs/QUICKSTART.md) to find a formula through a mediator, read a nonidentification result, and use an experimental distribution.

## Algorithms and references

- [Choose an algorithm](docs/CHOOSE_AN_ALGORITHM.md) matches your task, graph, and available distributions to a Python function and its result type.
- Find the graph types and separation queries in [Graph operations](docs/reference/GRAPH_OPERATIONS.md). See [PAG discovery](docs/reference/PAG_DISCOVERY.md) for learning with latent variables and [Intervention design](docs/reference/INTERVENTION_ALGORITHMS.md) for selecting experiments.
- See [Identification and recovery](docs/reference/PUBLISHED_IDENTIFICATION.md) for symbolic formulas and their assumptions and [Estimation from data](docs/CHOOSE_AN_ALGORITHM.md#estimate-an-effect-from-data) for estimator examples.
- [Notation across papers](https://github.com/snu-causality-lab/open-causal-science/tree/main/docs/notation) maps paper symbols to CGA inputs. [Open Causal Science](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/cga.md) links CGA functions to Lean theorems and shows how to compare their results on specific examples.

## Verification

To test code in a source checkout, activate its virtual environment and run the following commands from the checkout root.

```sh
python -m pip install -e '.[test]'
python -m pytest
```

With the same test dependencies, `make test PYTHON=python` also checks the C library, compares its outputs with reference implementations, and runs AddressSanitizer and UndefinedBehaviorSanitizer checks. This requires Make and a C11 compiler that supports both sanitizers.

[Contributor instructions](AGENTS.md) show how to run a focused test. [Paper fixtures](tests/fixtures/papers/) give concrete inputs and expected results from published examples. To check an installed wheel against its source tag, use the [release instructions](docs/RELEASING.md).

## License

CGA is available under the [MIT License](LICENSE).
