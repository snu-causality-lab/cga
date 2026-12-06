# Causal Graph Algorithms

Given a causal graph, use CGA to check graphical separation, find covariates to adjust for, derive a symbolic formula for a treatment effect, or estimate it from data for supported designs. CGA implements published methods in Python and provides a C11 library for selected operations.

- [Quickstart](docs/QUICKSTART.md) follows one treatment effect through adjustment and identification with observational and experimental data.
- [Choose an algorithm](docs/CHOOSE_AN_ALGORITHM.md) matches your query, graph type, and available distributions to a Python function and explains its results.
- [Notation for causal graphs](https://github.com/snu-causality-lab/open-causal-science/tree/main/docs/notation) maps paper notation and assumptions to CGA contracts and Lean results.

## Install

CGA is in alpha and requires Python 3.11 or later. Clone or download this version of the source and run the following from its root to use the APIs described here.

```sh
python -m pip install .
```

For a published Python wheel, download the `.whl` from [GitHub Releases](https://github.com/snu-causality-lab/cga/releases) and install it with `python -m pip install path/to/downloaded.whl`. Match the version in the filename to its `v`-prefixed [source tag](https://github.com/snu-causality-lab/cga/tags) for that version's documentation.

[Build the C11 library from source](docs/native.md)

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

The references give each method's source, supported inputs, and result semantics.

<details>
<summary>Browse the full algorithm catalog</summary>

| Topic | Operations and contracts |
| --- | --- |
| Graphs, equivalence and CI | Graph views, d- and m-separation, latent projection, ancestral marginalization and selection, maximal extension, CPDAG/MPDAG construction, GES operator validity, DAG and MAG equivalence, and conditional independence. [Graph operations](docs/reference/GRAPH_OPERATIONS.md) · [MAG and PAG construction and listing](docs/reference/MAG_ENUMERATION.md) · [ADMG to MAG](docs/reference/ADMG_TO_MAG.md) · [FCI orientation](docs/reference/FCI_ORIENTATION.md) |
| ADMG Markov properties | [Observational head–tail partition and ordered-local CI](docs/reference/ADMG_MARKOV.md) for an ancestral set. |
| Chordal graphs | [Perfect elimination orders and elimination forests](docs/reference/CHORDAL.md) for undirected graphs. |
| Constrained separators | Construct, minimize or enumerate separators with required, allowed or weighted vertices. [Separator search and the authors’ 2023 corrigendum](docs/reference/SEPARATOR_SEARCH.md) |
| Adjustment | General adjustment, efficient DAG and optimal mixed-graph sets, conditional and sequential adjustment, front-door mediators, and local sufficient selection rules. [DAG and O-set](docs/reference/DAG_ADJUSTMENT.md) · [Runge](docs/reference/RUNGE_ADJUSTMENT.md) · [Smucler et al.](docs/reference/SMUCLER_ADJUSTMENT.md) · [Conditional](docs/reference/CONDITIONAL_ADJUSTMENT.md) · [Sequential](docs/reference/SEQUENTIAL_ADJUSTMENT.md) · [Front-door search](docs/reference/FRONTDOOR_ADJUSTMENT.md) · [Local selection](docs/reference/LSAS_SELECTION.md) |
| Identification and recovery | ID, IDC, gID, c-gID, observational formula simplification, marginal PAG and MPDAG identification, Tian adjustment, CADMG and kernel fixing, and selection recovery with optional external data. [Identification and recovery](docs/reference/PUBLISHED_IDENTIFICATION.md) · [ID pruning](docs/reference/ID_PRUNING.md) · [ID formula simplification](docs/reference/PUBLISHED_IDENTIFICATION.md#simplify-an-observational-id-formula) · [Observational equality constraints](docs/reference/TIAN_CONSTRAINTS.md) |
| Path-specific effects | Identify a path-specific contrast's outcome distribution or return a recanting district or ordinary ID hedge. [Path-specific identification](docs/reference/PATH_SPECIFIC_EFFECT.md) · [Recanting districts](docs/reference/PUBLISHED_IDENTIFICATION.md#recanting-districts) |
| DAG equivalence classes | Count or sample DAG representatives of a CPDAG, or enumerate parent sets for IDA. [Counting and sampling](docs/reference/CPDAG_SAMPLING.md) · [IDA parent sets](docs/reference/IDA.md) |
| Experimental design | Perfect-intervention DAG equivalence, skeleton edge separation, minimum-cost intervention for a district kernel, and proxy experiment design for adjustment. [Experimental design](docs/reference/EXPERIMENTAL_DESIGN.md) · [Interventional essential graphs](docs/reference/INTERVENTIONAL_ESSENTIAL_GRAPHS.md) |
| Linear graphical models | Trek separation by given left and right blockers in a DAG. [Trek separation](docs/reference/TREK_SEPARATION.md) |
| Soft interventions | Augmented MAGs and equivalence for controlled and unknown-target soft regimes. [Soft intervention graphs](docs/reference/SOFT_INTERVENTION.md) |
| Missing data | Graphical recovery criteria, full-law formulas, and direct testability. [Missing-data graphs](docs/reference/MISSINGNESS.md) · [Full-law formulas](docs/reference/MISSING_DATA_FULL_LAW.md) |
| Counterfactuals | Single-world templates and identification, treatment on the treated, experiment source selection for given factors, and counterfactual rule checks. [SWIG](docs/reference/SWIG.md) · [Identification](docs/reference/PUBLISHED_IDENTIFICATION.md#counterfactuals) · [Effect on the treated](docs/reference/EFFECT_ON_TREATED.md) · [CTFIDU source selection](docs/reference/CTFIDU_SOURCE.md) · [Calculus](docs/reference/COUNTERFACTUAL_CALCULUS.md) |
| Estimation | Front-door plug-in means, graphical conditions and binary bounds for IV, and finite proximal bridge means. [Front-door estimation](docs/reference/FRONTDOOR_ESTIMATION.md) · [IV and 2SLS](docs/reference/IV_ESTIMATION.md) · [Proximal](docs/reference/PROXIMAL_ESTIMATION.md) · [DML example](docs/reference/DML_ESTIMATION.md) |
| C11 library | Separation, projection, ancestral graph checks, MAG equivalence, loyal equivalent graph enumeration, and DAG adjustment validity. [Native API and bounds](docs/native.md) |

</details>

## Verification

The Python tests include [published examples and regression fixtures](tests/fixtures/papers/). The [Open Causal Science proof map](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/cga.md) identifies the corresponding Lean statements and replays.

```sh
python -m pip install -e '.[test]'
python -m pytest
```

With Make and a C11 compiler that supports ASan and UBSan, `make test PYTHON=python` runs the Python suite, C contracts, differential checks, and sanitizer checks.

The [release guide](docs/RELEASING.md) covers versioning and running the Quickstart from an installed wheel.

<details>
<summary>Replay the Lean separation results</summary>

In a checkout of the [matching Lean revision](https://github.com/snu-causality-lab/open-causal-science/tree/fb92293741a2aac754c07193eb369d995d28745b), use the pinned toolchain to export the verdicts.

```sh
lake build
lake env lean replay/MSeparation.lean > m-separation.json
lake env lean replay/DSeparation.lean > d-separation.json
```

In this CGA checkout with the Python package installed, compare the 432 queries from the nine published mixed graphs and the 7,040 queries on four-vertex DAGs.

```sh
python tests/compare_lean_mseparation.py /path/to/m-separation.json
python tests/compare_lean_dseparation.py /path/to/d-separation.json
```

The [mixed-graph worklist proof and replay](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/cga.md#compare-the-mixed-graph-arrival-search) also cover bow-capable ADMGs and ancestral graphs with undirected edges. Generate `mixed-separation.json` with the linked Lean exporter and replay it against CGA and the independent simple-edge-path oracle.

```sh
python tests/compare_lean_mixed_separation.py /path/to/mixed-separation.json
```

</details>

## License

Causal Graph Algorithms is available under the [MIT License](LICENSE).
