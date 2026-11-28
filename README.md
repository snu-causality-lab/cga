# Causal Graph Algorithms

Causal Graph Algorithms implements published methods for causal graphs in Python. The C11 library provides selected bounded graph operations.

```python
from causal_graph_algorithms import DAG, d_separated, find_adjustment_set

graph = DAG.from_text("Z --> X --> Y; Z --> Y")
assert not d_separated(graph, "X", "Y", given="Z")
assert find_adjustment_set(graph, interventions="X", outcomes="Y").vertices == ("Z",)
```

## Install

Use Python 3.11 or later. To use the APIs documented in this checkout, install from its root.

```sh
python -m pip install .
```

For a released wheel, see the API references at its source tag. [GitHub releases](https://github.com/snu-causality-lab/cga/releases)

Follow one effect through adjustment, observational identification and experimental identification in the [Quickstart](docs/QUICKSTART.md). To find the right operation for a graph and data source, use the [algorithm guide](docs/CHOOSE_AN_ALGORITHM.md).

## Algorithms and references

| Topic | Operations and contracts |
| --- | --- |
| Graphs, equivalence and CI | Graph views, d- and m-separation, latent projection, ancestral marginalization and selection, maximal extension, CPDAG/MPDAG construction, GES operator validity, DAG and MAG equivalence, and conditional independence. [Graph operations](docs/reference/GRAPH_OPERATIONS.md) · [MAG and PAG construction and listing](docs/reference/MAG_ENUMERATION.md) |
| ADMG Markov properties | [Observational head–tail partition and ordered-local CI](docs/reference/ADMG_MARKOV.md) for an ancestral set. |
| Chordal graphs | [Perfect elimination orders and elimination forests](docs/reference/CHORDAL.md) for undirected graphs. |
| Constrained separators | Construct, minimize or enumerate separators with required, allowed or weighted vertices. [Separator search and the authors’ 2023 corrigendum](docs/reference/SEPARATOR_SEARCH.md) |
| Adjustment | General adjustment, efficient DAG and optimal mixed-graph sets, conditional and sequential adjustment, and local sufficient selection rules. [DAG and O-set](docs/reference/DAG_ADJUSTMENT.md) · [Runge](docs/reference/RUNGE_ADJUSTMENT.md) · [Smucler et al.](docs/reference/SMUCLER_ADJUSTMENT.md) · [Conditional](docs/reference/CONDITIONAL_ADJUSTMENT.md) · [Sequential](docs/reference/SEQUENTIAL_ADJUSTMENT.md) · [Local selection](docs/reference/LSAS_SELECTION.md) |
| Identification and recovery | ID, IDC, gID, c-gID, marginal PAG and MPDAG identification, Tian adjustment, CADMG and kernel fixing, and selection recovery with optional external data. [Identification and recovery](docs/reference/PUBLISHED_IDENTIFICATION.md) |
| Path-specific effects | Find a recanting district and its path witnesses in a DAG or ADMG. [Recanting districts](docs/reference/PUBLISHED_IDENTIFICATION.md#recanting-districts) |
| IDA | Local and joint parent-set enumeration for CPDAGs. [IDA parent sets](docs/reference/IDA.md) |
| Experimental design | Perfect-intervention DAG equivalence, skeleton edge separation, minimum-cost intervention for a district kernel, and proxy experiment design for adjustment. [Experimental design](docs/reference/EXPERIMENTAL_DESIGN.md) |
| Linear graphical models | Trek separation by given left and right blockers in a DAG. [Trek separation](docs/reference/TREK_SEPARATION.md) |
| Soft interventions | Augmented MAGs and equivalence for controlled and unknown-target soft regimes. [Soft intervention graphs](docs/reference/SOFT_INTERVENTION.md) |
| Missing data | Graphical target and full-law recovery criteria and direct testability. [Missing-data graphs](docs/reference/MISSINGNESS.md) |
| Counterfactuals | Single-world templates and identification, experiment source selection for given factors, and counterfactual rule checks. [SWIG](docs/reference/SWIG.md) · [Identification](docs/reference/PUBLISHED_IDENTIFICATION.md#counterfactuals) · [CTFIDU source selection](docs/reference/CTFIDU_SOURCE.md) · [Calculus](docs/reference/COUNTERFACTUAL_CALCULUS.md) |
| C11 library | Separation, projection, ancestral graph checks, MAG equivalence, loyal equivalent graph enumeration, and DAG adjustment validity. [Native API and bounds](docs/native.md) |

Results retain the assumptions and failure meanings of their operation. An empty adjustment set can be a successful result. Identification returns symbolic expressions with their declared probability sources. The caller supplies the distributions and causal premises needed to interpret a result.

## Verification

The Python tests include [published examples and regression fixtures](tests/fixtures/papers/). The [Open Causal Science proof map](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/cga.md) identifies the corresponding Lean statements and replays.

```sh
python -m pip install -e '.[test]'
python -m pytest
```

With Make and a C11 compiler that supports ASan and UBSan, `make test` runs the Python suite, C contracts and differential checks.

The [release guide](docs/RELEASING.md) covers versioning and running the Quickstart from an installed wheel.

### Lean replays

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

The [mixed-graph worklist proof and replay](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/cga.md#compare-the-mixed-graph-arrival-search)
also cover bow-capable ADMGs and ancestral graphs with undirected edges. Generate
`mixed-separation.json` with the linked Lean exporter and replay it against CGA
and the independent simple-edge-path oracle.

```sh
python tests/compare_lean_mixed_separation.py /path/to/mixed-separation.json
```

## License

Causal Graph Algorithms is available under the [MIT License](LICENSE).
