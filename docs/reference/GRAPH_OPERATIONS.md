# Graph operations

## Restrict a CPDAG to a possibly ancestral set

`restrict_cpdag(graph, retained)` retains the given vertices and the edges
between them. The retained set must contain every possible parent of
each of its vertices. A crossing reversible edge or a compelled arrow into
the set raises `PDAGDomainError`. Any retained set passing the check yields
the same CPDAG as restricting any represented DAG and then computing its
observational essential graph.

```python
from causal_graph_algorithms import CPDAG, EndpointMarkedGraph, restrict_cpdag

graph = CPDAG.from_graph(EndpointMarkedGraph.from_text("X --> M; Z --> M; M --> D"))
restricted = restrict_cpdag(graph, ("X", "Z", "M"))
assert "D" not in restricted.topology.nodes
```

[Schubert, Claassen and Magliacane, Lemma 3.1](https://proceedings.mlr.press/v258/schubert25a.html) ·
[OCS companion](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/schubert-claassen-magliacane-2025-snap.md)

## Compare the Lean graph replays

From the CGA source root, use the environment from [installation](../../README.md#install) and the checked-in OCS JSON fixtures. `PYTHONPATH` selects the source in the current checkout. [CGA `4fead60`](https://github.com/snu-causality-lab/cga/tree/4fead609adb1cf571601185df55a78595476c232) · [OCS fixtures at `60a1b41`](https://github.com/snu-causality-lab/open-causal-science/tree/60a1b41ff7c0d9e28c0e64d6dd52fdef8f62d821/replay/fixtures)

```sh
PYTHONPATH=python/src python -B tests/compare_lean_graph_operations.py /path/to/open-causal-science/replay/fixtures
```

The script reports 3 independence-map and 3 ancestral-instrument comparisons, plus 35 verdicts from the σ-separation fixture. The σ verdicts use the public API. One ordinary m-separation verdict on a cyclic graph uses an internal function. Add `--chain-graphs` for 20 more LWF and AMP separation or LWF minimal-separator checks. The OCS proof map also gives the commands for generating fresh JSON. [Lean exporters and proof scope](https://github.com/snu-causality-lab/open-causal-science/blob/60a1b41ff7c0d9e28c0e64d6dd52fdef8f62d821/docs/cga.md#compare-independence-maps-ancestral-instruments-and-σ-separation)

## Latent projection, ancestral marginalization and selection

`latent_projection(graph, retained)` accepts a `DAG` or an
`AcyclicDirectedBidirectedGraph` and returns an acyclic directed–bidirected graph
on the retained vertices. The source definition allows a directed and a
bidirected edge between the same vertices. See [Richardson, Evans, Robins and
Shpitser (2023), Supplementary Material § A](https://doi.org/10.1214/22-AOS2253)
and [Evans (2021), Section 2](https://proceedings.mlr.press/v161/evans21a.html).

```python
from causal_graph_algorithms import DAG, latent_projection

graph = DAG.from_text("L --> X; L --> Y; X --> Y")
projected = latent_projection(graph, ("X", "Y"))
assert projected.topology.directed == {("X", "Y")}
assert projected.topology.bidirected == {("X", "Y")}
```

The two edges form a bow. Keep the directed–bidirected topology for
serialization or projection queries. [Conversion limits](#topology-conversion-serialization-and-rendering)

`ancestral_marginal_condition_transform(graph, conditioned=(), marginalized=())`
implements Richardson–Spirtes's `G[S,L]` on an `AncestralGraph` or
`MaximalAncestralGraph`. The result is a maximal ancestral graph on the vertices
outside the disjoint selection and latent sets. See [Richardson and Spirtes
(2002), Section 4](https://doi.org/10.1214/aos/1031689015). [Projection](../../tests/python/test_projection_contract.py)
and [ancestral-transform](../../tests/python/test_ancestral_transform_contract.py)
tests include exact figure regressions and definition-level reference checks.

`induced_subgraph(graph, retained)` restricts vertices and keeps edges between
retained vertices. It accepts raw `DirectedBidirectedGraph` and `EndpointMarkedGraph`
topologies as well as `DAG`, acyclic directed–bidirected, ancestral and maximal
ancestral views. The result preserves the input graph view. Use
`find_nonmaximality_witness(graph)` for a nonadjacent vertex pair with a primitive
inducing path, or `maximal_ancestral_extension(graph)` to preserve the graph's
m-separation model while adding the required edges. The [maximality tests](../../tests/python/test_maximality_contract.py)
reproduce Richardson–Spirtes Figures 9 and 13.

## PAG views and orientation

| Operation | Represented object |
| --- | --- |
| `ClosedPAG.from_mag(mag)` | The full Markov equivalence class of the validated MAG, including any members with undirected edges. |
| `CausalPAG.from_mag(mag)` | The restriction to members without undirected edges for no-selection causal queries. The input MAG must also have no undirected edges. |
| `orient_fci_skeleton(skeleton, separating_sets=...)` | Raw `EndpointMarkedGraph` output from applying the orientation rules to a supplied skeleton and separating sets. The caller establishes validity of those inputs. |

[PAG construction and class listing](MAG_ENUMERATION.md) · [FCI orientation](FCI_ORIENTATION.md)

## Topology conversion, serialization and rendering

| Operation | Input and output |
| --- | --- |
| `directed_bidirected_to_endpoint_marked(graph)` | Converts raw directed–bidirected topology with at most one edge per pair to endpoint-marked topology. A bow raises `LossyConversionError`. |
| `endpoint_marked_to_directed_bidirected(graph)` | Converts raw topology containing directed and bidirected edges. Circle marks and undirected edges raise `LossyConversionError`. |
| `graph_to_canonical_json(graph)` and `graph_from_json(data)` | Round-trip raw topology with schema `cga.graph/1` in declared vertex order. Invalid data raises `SchemaError`. |
| `graph_from_text(text, family=...)` and `graph_to_text(graph)` | Parse with `family="directed-bidirected"` (the default) or `family="endpoint-marked"` and render in canonical text form. |
| `graph_to_svg(graph)` | Deterministic SVG rendering for small supported graph views and raw topologies. |

## Ancestry and possible paths

The topology methods `directed_ancestors_*` and `directed_descendants_*`
follow directed paths. In an ancestral graph, `anterior_*` also permits
undirected edges before the directed part of a path into the seed.
The `_reflexive` methods retain the seeds, and the `_strict` methods exclude
the entire seed set.

On `EndpointMarkedGraph`, `possible_ancestors_*` and `possible_descendants_*`
use consecutive edges, with no arrowhead pointing backward along the path.
[Conditional adjustment](CONDITIONAL_ADJUSTMENT.md) and
[MPDAG identification](PUBLISHED_IDENTIFICATION.md#equivalence-classes) use
a path criterion that also checks backward arrowheads on chords. In the MPDAG
`A — B — C` with `C → A`, the edgewise test reaches `C` along `A — B — C`.
The chord-aware test rejects this path because `C → A` points into its start.
[LaPlante and Perković, §2](https://proceedings.mlr.press/v238/laplante24a/laplante24a.pdf#page=3) · [Perković, Example 3.8](https://proceedings.mlr.press/v124/perkovic20a/perkovic20a.pdf#page=6)

## PDAGs, Meek rules, and background knowledge

```text
PDAG.from_graph(endpoint_topology)
CPDAG.from_dag(dag)
CPDAG.from_graph(endpoint_topology)
MPDAG.from_graph(endpoint_topology)
BackgroundKnowledge(*, required=(), forbidden=())
find_consistent_dag_extension(pdag_or_cpdag_or_mpdag)
meek_closure(pdag_or_cpdag_or_mpdag, *, knowledge=None)
dag_markov_equivalent(dag1, dag2)
```

The three sealed views have distinct meanings. PDAG proves directed/undirected
marks and no directed cycle, but permits an empty consistent extension set.
CPDAG proves the full essential graph of a DAG MEC. MPDAG proves all invariant
orientations of its consistent extension set, potentially restricted by knowledge.
Semidirected cycles can be valid: `A → B`, `B — C`, `C — A` is extendable.
A chordless undirected four-cycle is acyclic but has no consistent DAG extension.
Tail-tail edges in these views express unresolved DAG orientation. In ancestral
graphs they represent undirected edges in the selection model.

Extensions preserve the original skeleton, directed edges, and **exact unshielded
colliders** using [Dor–Tarsi's potential-sink construction](https://ftp.cs.ucla.edu/pub/stat_ser/r185-dor-tarsi.pdf).
Closure implements [Meek R1–R4](https://arxiv.org/abs/1302.4972);
the applicability to arbitrary extendable PDAGs is also described in
[Luttermann et al. 2023](https://proceedings.mlr.press/v213/luttermann23a.html).
CPDAG construction orients the DAG pattern and closes it. `CPDAG.from_graph`
validates by an exact essential-graph roundtrip; a two-node DAG `A → B` is not
accepted as a CPDAG since its full MEC is `A — B`.

Knowledge describes direct required/forbidden edges. Requiring a nonedge is
inconsistent; forbidding a nonedge is vacuous. Forbidding one orientation of an
adjacency forces its reverse; forbidding both removes all extensions. Unknown
labels raise `PDAGDomainError`. Knowledge must preserve the original collider
set: requiring `A → B ← C` in the CPDAG `A — B — C` is inconsistent even though
the proposed DAG is acyclic. All knowledge is imposed before closure; a new
collider or cycle cannot silently redefine the original class.

The extension finder returns a `DAG` or `NoConsistentExtension`; closure returns
an `MPDAG` or `NoConsistentExtension`. Failure distinguishes `input_unextendable`
and `background_inconsistent`. Malformed graph views and labels raise
`PDAGDomainError`. Failures retain the supplied `knowledge` object, and labels are
validated even when the input's extension set is empty. This is a reference
implementation with repeated scans. DAG equivalence compares exact labels
regardless of declaration order. Use `.topology` with the text, JSON, and
SVG adapters. [IDA parent-set enumeration from a CPDAG](IDA.md)

For directed graphs with feedback, use [cyclic d-Markov equivalence](CLAASSEN_DISCOVERY.md#cyclic-equivalence). The [σ-separation API](SIGMA_SEPARATION.md) checks individual graphical separation queries under its own criterion.

## GES operator validity

`ges_insert_is_valid` and `ges_delete_is_valid` test candidate Insert and Delete
moves on a `CPDAG`. For vertices `X` and `Y`, let `N(Y,X)` be the undirected
neighbors of `Y` adjacent to `X`. Insert requires nonadjacent endpoints and a
set `tails` of undirected neighbors of `Y` nonadjacent to `X`. The union of
`N(Y,X)` and `tails` must be a clique and meet every semidirected path from
`Y` to `X`. Delete requires an undirected `X — Y` or directed `X → Y` edge
and a subset `heads` of `N(Y,X)`. The nodes in `N(Y,X)` outside `heads`
must form a clique.
[Chickering (2002), Definitions 12–14 (PDF pp. 21–22)](https://jmlr.org/papers/volume3/chickering02b/chickering02b.pdf#page=21) · [Theorems 15 and 17](https://jmlr.org/papers/volume3/chickering02b/chickering02b.pdf#page=22)

Each set argument accepts one label or an iterable of labels. A candidate with
known vertices but incompatible edges or sets returns `False`. Unknown labels
and inputs outside the `CPDAG` view raise `PDAGDomainError`. These predicates
check whether editing one edge of a DAG representative realizes the operator's
result. [Lean proof on essential graphs](https://github.com/snu-causality-lab/open-causal-science/blob/51af06a9f7e0691cbfcc7e9fee8f81c0be8d6f29/docs/papers/chickering-2002-greedy-equivalence-search.md#the-validity-tests-together)

```python
from causal_graph_algorithms import CPDAG, DAG, ges_delete_is_valid, ges_insert_is_valid

chain = CPDAG.from_dag(DAG.from_text("X --> P --> Q --> Y"))
assert not ges_insert_is_valid(chain, "X", "Y")
assert ges_insert_is_valid(chain, "X", "Y", tails="Q")

diamond = CPDAG.from_dag(
    DAG.from_text("X --> Y; X --> P; X --> Q; Y --> P; Y --> Q")
)
assert not ges_delete_is_valid(diamond, "X", "Y")
assert ges_delete_is_valid(diamond, "X", "Y", heads="P")
```

## CI values, oracles, and graphoid deductions

`d_separated_sets` and `m_separated_sets` require both endpoint sets to be
nonempty. The endpoint sets and the conditioning set must be pairwise disjoint.

`CIStatement(left, right, given=())` uses sets, canonicalizes symmetry, and requires
pairwise disjoint roles. A string denotes one vertex label. An empty left or
right set denotes trivial CI. `CIScope(nodes)` declares the allowed labels.

`CIOracle` is a callable protocol taking one `CIStatement` and returning **bool**.
`SeparationCIOracle(graph)` returns `True` for a valid trivial statement and
checks exact separation otherwise. Under the Markov property, separation entails
distributional CI. Inferring distributional dependence from connection requires
faithfulness.
`CachedCIOracle(oracle, max_entries=10000)` caches symmetric queries and records
underlying `calls` and `cache_hits`. Eviction preserves answers. It does not certify
the oracle or convert a p-value/unknown into a Boolean. Statistical CI decisions
need a separate adapter and uncertainty contract.

```python
from causal_graph_algorithms import CIStatement, CIScope, derive_ci_closure

scope = CIScope(("X", "Y", "W", "Z"))
closure = derive_ci_closure(
    scope,
    (CIStatement("X", "Y", "Z"), CIStatement("X", "W", ("Y", "Z"))),
    max_statements=100,
)
assert closure.contains(CIStatement("X", ("Y", "W"), "Z"))
```

`derive_ci_closure(scope, premises, *, max_statements, axioms=GraphoidAxioms(),
max_rule_checks=1000000)` returns a completed selected-rule closure with ordered
`CIDerivation` records. Semi-graphoid symmetry, decomposition, weak union, and
contraction are always enabled. Intersection and composition require explicit
flags in `GraphoidAxioms`. The [primary axiom record, Sadeghi–Soo 2022, §2.2](https://jmlr.org/papers/v23/21-0425.html)
states their scopes: positivity supplies intersection, while composition is an
additional property and is not supplied by positivity alone. This function
validates syntax; it does not check that premises or optional assumptions are true.

`closure.contains(s) == False` means **underivable**, never dependent. The completed
closure covers these selected inference rules, not general probabilistic CI
implication. Trivial statements are implicit and consume no statement budget.
Either budget raises `CIResourceLimitError` atomically, without a partial closure
being presented as a completed answer. Bad labels, flags, or budgets raise
`CIDomainError`. Enumeration and pair scans can be exponential; budgets are part
of the public call, not a scalability claim.
