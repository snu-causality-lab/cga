# Graph algorithms for targeted and latent-variable discovery

## Local optimal adjustment

On an exact CPDAG and a treatment–outcome pair, `load_amenable` applies the
sibling tests in LOAD Lemma 4.3. Supply an exact CI oracle or let the function
query a consistent DAG extension. `load_local_amenability_test` exposes the
query for a single treatment sibling.

For an amenable pair with a possibly causal path,
`load_modified_forbidden_projection` constructs the marked projection and
`load_optimal_adjustment_set` reads the outcome parents after excluding the
treatment. The projection returns a PDAG. The published CPDAG conclusion in
Lemma 4.4 has a counterexample in the authors' identifiable example. The O-set
readout on that example still gives the two parents reported by the authors.
These operations apply to the graphical branch of LOAD with a causally
sufficient model and a faithful CI oracle.
[AISTATS 2026](https://proceedings.mlr.press/v300/schubert26a.html) ·
[Author examples](https://github.com/matyasch/load#examples) ·
[Tests](../../tests/python/test_load.py)

## Cyclic equivalence

`cyclic_markov_equivalent` compares directed graphs by the corrected cyclic
equivalence conditions. `cyclic_partial_ancestral_graph` computes the
corresponding representation from the CMAG stage. Inputs can contain directed
cycles and use d-separation. The graph comparison uses no CI oracle. Use
`cyclic_markov_graph` to inspect the intermediate real and virtual adjacencies.
The tests compare the corrected characterization and CPAG against exhaustive
graphical d-separation on a bounded directed graph universe.
[UAI 2023](https://proceedings.mlr.press/v216/claassen23a.html) ·
[Authors' correction](https://arxiv.org/abs/2309.03092v1) ·
[Tests](../../tests/python/test_cyclic_equivalence.py)

## FCI+ D-SEP search

`dsep_hierarchy` takes a separating-set record and a seed set.
`fci_plus_oracle_skeleton` starts with degree-bounded adjacency search, adds
dependency-based arrowheads and uses adjacent seed pairs and their separator
hierarchies to search for D-SEP links. The result retains the first and
refined skeletons, separating sets, deleted D-SEP links and CI call count.
The implementation rechecks a conservative superset of the paper's candidate
pattern after deletions. It takes explicit query and candidate budgets.
The optional `orient()` method applies Zhang's orientation rules from the
refined skeleton and its recorded separating sets.
[UAI 2013](https://proceedings.mlr.press/r11/claassen13a.html) ·
[Tests](../../tests/python/test_fci_plus.py)

## Marginal target screening

`snap_zero` runs the marginal round of SNAP. The screening graph can have two
heads on an edge present in the marginal dependency skeleton. Its output is
the induced partial graph on retained vertices. The oracle guarantees assume
causal sufficiency and faithfulness.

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

`pc_with_background_knowledge` learns a directed equivalence class subject to
known arrows, adjacencies and gaps. A second pass finds a separating set for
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

[Author paper and code](https://matyasch.github.io/bk/) ·
[Tests](../../tests/python/test_schubert_discovery.py)

## Greedy PAG Search graph operations

`gps_markov_class` returns a MAG's skeleton, ordered triples and core PAG.
`gps_completed_pag` completes the marks with the district orientation in
Algorithm 2. The district is formed among the identified parents of a vertex.
The implementation follows the authors' operational rule and refines only
circle marks at the discriminated source, preserving fixed arrowheads.
The graph operations take a validated MAG as input.
[UAI 2022](https://proceedings.mlr.press/v180/claassen22a.html) ·
[Author implementation](https://github.com/tomc-ghub/gps_uai2022/blob/main/mec_to_cpag.m) ·
[Tests](../../tests/python/test_greedy_pag_search.py)
