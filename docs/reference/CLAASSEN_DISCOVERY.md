# Graph algorithms for targeted and latent-variable discovery

Use these Python functions with validated graphs or exact conditional
independence (CI) decisions. The examples build their inputs directly in
`causal_graph_algorithms`.

## Local optimal adjustment

On an exact CPDAG and a treatment–outcome pair, `load_amenable` applies the
sibling tests in LOAD Lemma 4.3. Supply an exact CI oracle or let the function
query a consistent DAG extension. `load_local_amenability_test` exposes the
query for a single treatment sibling.

Projection and O-set readout require an amenable pair with a possibly
causal path. Both raise `LOADDomainError` if either condition fails.
`load_modified_forbidden_projection` returns a `PDAG` and
`load_optimal_adjustment_set` returns its outcome parents excluding the
treatment. These operations assume a causally sufficient, faithful model.

In the authors' identifiable example, the projection retains `0 → 2` and
the O-set is `{3, 4}`. The full observational CPDAG of a projected DAG
extension has `0 — 2`. This example refutes the CPDAG conclusion in
Lemma 4.4.

```py
from causal_graph_algorithms import CPDAG, DAG, DirectedBidirectedGraph, Mark
from causal_graph_algorithms import (
    find_consistent_dag_extension,
    load_modified_forbidden_projection,
    load_optimal_adjustment_set,
)

dag = DAG.from_graph(DirectedBidirectedGraph(
    nodes=("0", "1", "2", "3", "4"),
    directed=(("0", "1"), ("1", "2"), ("3", "0"), ("4", "0"), ("3", "2"), ("4", "1")),
))
cpdag = CPDAG.from_dag(dag)
projection = load_modified_forbidden_projection(cpdag, treatment="0", outcome="2")
assert projection.topology.edge("0", "2") == (Mark.TAIL, Mark.ARROW)
assert set(load_optimal_adjustment_set(cpdag, treatment="0", outcome="2")) == {"3", "4"}
extension = find_consistent_dag_extension(projection)
assert isinstance(extension, DAG)
assert CPDAG.from_dag(extension).topology.edge("0", "2") == (Mark.TAIL, Mark.TAIL)
```

[AISTATS 2026](https://proceedings.mlr.press/v300/schubert26a.html) ·
[Author examples](https://github.com/Matyasch/load/blob/7febfc68d477b82b07e52aa50e454339f6e0ebcd/README.md#examples) ·
[Tests](../../tests/python/test_load.py)

## Cyclic equivalence

`cyclic_markov_equivalent` compares graphs on the same labeled vertices
under ordinary d-separation. Both it and `cyclic_partial_ancestral_graph`
accept a `DAG` or a `DirectedBidirectedGraph` containing only directed
edges. Use `cyclic_markov_graph` to inspect the intermediate real and
virtual adjacencies. For σ-separation, see [σ-separation](SIGMA_SEPARATION.md).

In Figure 1 the two cyclic graphs have the same d-separations. The returned
cyclic partial ancestral graph (CPAG) records the virtual collider triples.

```py
from causal_graph_algorithms import DirectedBidirectedGraph
from causal_graph_algorithms import cyclic_markov_equivalent, cyclic_partial_ancestral_graph

cycle = (("C", "D"), ("D", "C"))
first = DirectedBidirectedGraph(nodes=tuple("ABCD"), directed=(("A", "C"), ("B", "D"), *cycle))
second = DirectedBidirectedGraph(nodes=tuple("ABCD"), directed=(("A", "D"), ("B", "C"), *cycle))
assert cyclic_markov_equivalent(first, second)
cpag = cyclic_partial_ancestral_graph(first)
assert cpag.virtual_v_structures == (("A", "C", "B"), ("A", "D", "B"))
```

The regression also compares the corrected characterization and the CPAG
with independent path-based d-separation on all 4,096 loop-free directed
graphs on four labeled vertices.
[UAI 2023](https://proceedings.mlr.press/v216/claassen23a.html) ·
[Authors' correction](https://arxiv.org/abs/2309.03092v1) ·
[Tests](../../tests/python/test_cyclic_equivalence.py)

## FCI+ D-SEP search

`fci_plus_oracle_skeleton` assumes an exact, faithful CI oracle for a MAG
without selection edges. Supply `max_degree` as an upper bound on that MAG's
maximum degree. The routine starts with degree-bounded adjacency search, adds
dependency-based arrowheads, then searches for D-SEP links using neighboring
seed pairs and their separator hierarchies. `dsep_hierarchy` exposes the
hierarchy step for a separating-set record and seed set.

`max_queries` caps distinct CI queries and `max_candidates` caps candidate
seed–subset pairs across the refinement. Each defaults to 100,000. Exceeding
either limit raises `SearchBudgetExceeded`. The routine rechecks a
conservative superset of the paper's candidate pattern after each deletion.

In Figure 4(b), the refinement removes `X–Y` using a separator that
includes `Z`. Use `result.initial` for the starting skeleton and
`result.refined` for its replacement. `result.oracle_queries` counts calls
to the oracle. `result.orient()` returns the endpoint topology from
applying Zhang's orientation rules to the refined skeleton and separators.

```py
from causal_graph_algorithms import MaximalAncestralGraph, SeparationCIOracle
from causal_graph_algorithms import fci_plus_oracle_skeleton

mag = MaximalAncestralGraph.from_text("X <-> U; V -> X; U -> Y; Y <-> V; Z -> U; Z -> V")
result = fci_plus_oracle_skeleton(
    ("X", "Y", "U", "V", "Z"), SeparationCIOracle(mag), max_degree=3,
)
assert result.dsep_links == (("X", "Y"),)
assert result.refined.separating_sets[frozenset(("X", "Y"))] == ("U", "V", "Z")
```

[UAI 2013](https://proceedings.mlr.press/r11/claassen13a.html) ·
[Tests](../../tests/python/test_fci_plus.py)

## Marginal target screening

`snap_zero` runs SNAP's marginal round. With causal sufficiency and
faithfulness, it removes only nonancestors of the targets. Retained vertices
are candidates. The partial graph induced by them can contain two arrowheads
on a spurious edge in the marginal dependency skeleton.

```py
from causal_graph_algorithms import DAG, DirectedBidirectedGraph, SeparationCIOracle, snap_zero

dag = DAG.from_graph(DirectedBidirectedGraph(
    nodes=("X", "Y", "Z"), directed=(("X", "Y"), ("Z", "Y")),
))
assert snap_zero(dag.topology.nodes, SeparationCIOracle(dag), targets="X").retained == ("X",)
```

[AISTATS 2025](https://proceedings.mlr.press/v258/schubert25a.html) ·
[Tests](../../tests/python/test_schubert_discovery.py)

## PC with background knowledge

`pc_with_background_knowledge` returns a `PCBackgroundResult` with an
`MPDAG` in `result.graph`. Supply known arrows, adjacencies and nonadjacencies.
A second pass finds a separating set for
each supplied gap before orienting colliders. That matters for the chain
$X\to V\to Y$, where assuming an empty separator at the known $X,Y$ gap would
orient a false collider. The initial pass uses stable adjacency snapshots.
Inputs assume consistent direct-edge knowledge and an exact oracle from a
causally sufficient faithful model. An unresolved supplied gap raises
`CIDomainError`.

```py
from causal_graph_algorithms import DAG, DirectedBidirectedGraph, SeparationCIOracle
from causal_graph_algorithms import pc_with_background_knowledge

dag = DAG.from_graph(DirectedBidirectedGraph(
    nodes=("X", "V", "Y"), directed=(("X", "V"), ("V", "Y")),
))
result = pc_with_background_knowledge(
    dag.topology.nodes, SeparationCIOracle(dag), gaps=(("X", "Y"),),
)
assert result.separating_sets[frozenset(("X", "Y"))] == ("V",)
```

[NeurIPS 2026](https://openreview.net/forum?id=GBk2ivbt6U) ·
[Checked paper](https://arxiv.org/abs/2607.10456v2) · [Author code](https://matyasch.github.io/bk/) ·
[Tests](../../tests/python/test_schubert_discovery.py)

## Greedy PAG Search graph operations

`gps_markov_class` computes a validated MAG's skeleton, ordered triples
and core PAG. `gps_completed_pag` returns the endpoint topology after
applying the district orientation in Algorithm 2, using the bidirected
districts of the subgraph induced by the identified parents. As in the
supplement and the authors' code, R4′ requires `U o→ Y` and
refines the circle at `U`. These functions implement the graph operations for a
supplied MAG. Score-based search is a separate stage.

In Figure 1 the core PAG has a tail at `C` and a circle at `E` on
`C–E`. Completion fixes the mark at `E` and preserves the arrowhead at
`D` on `D ↔ E`.

```py
from causal_graph_algorithms import Mark, MaximalAncestralGraph
from causal_graph_algorithms import gps_completed_pag, gps_markov_class

mag = MaximalAncestralGraph.from_text("A -> B; B <-> C; C <-> D; B -> E; C -> E; D <-> E")
assert gps_markov_class(mag).core_pag.edge("C", "E") == (Mark.TAIL, Mark.CIRCLE)
completed = gps_completed_pag(mag)
assert completed.edge("C", "E") == (Mark.TAIL, Mark.ARROW)
assert completed.edge("D", "E") == (Mark.ARROW, Mark.ARROW)
```

[UAI 2022](https://proceedings.mlr.press/v180/claassen22a.html) ·
[Supplement](https://proceedings.mlr.press/v180/claassen22a/claassen22a-supp.pdf) ·
[Author implementation](https://github.com/tomc-ghub/gps_uai2022/blob/aaf650be0abf7b4eb48d7b344bbcd5a962f2fc00/mec_to_cpag.m) ·
[Tests](../../tests/python/test_greedy_pag_search.py)
