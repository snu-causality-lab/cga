# Causal queries and discovery over clusters

Use `ClusterPartition` to give names to disjoint, nonempty groups of variables. The mapping order determines the order of clusters in results. Each cluster is one joint variable. Its values are complete assignments to its members.

- Use `project_cluster_dag` when you have a variable-level DAG or ADMG and a complete partition. Use `ClusterDAG.from_edges` when you have the arrows between clusters.
- Use `cluster_m_separated` and `identify_cluster_causal_effect` for queries on a validated C-DAG. Supply cluster labels for the outcomes, interventions, or conditioning set.
- Use `learn_cloc` when the generating process is causally sufficient and `learn_lccloc` when allowing latent confounding. Each takes a declared partition and a Boolean CI oracle over whole clusters.

## Construct a C-DAG and identify an effect

Projection records each directed or bidirected edge type present between distinct clusters. More than one variable-level edge of the same type gives one cluster-level edge. A partition that creates a directed cycle is inadmissible. `cluster_dag_is_compatible(micro, clustered)` checks that the partition covers the micrograph and that all cross-cluster edge types agree. [Anand et al., AAAI 2023, Definition 1](https://faculty.sites.iastate.edu/jtian/files/inline-files/aaai-23.pdf#page=3)

A C-DAG separation holds in every compatible micrograph. When the C-DAG permits a connection, at least one compatible micrograph has that connection. Observational ID uses the existing ADMG algorithm. An intervention on `X` jointly sets every member of `X`. An `IdentifiedEffect` exposes `.formula` in terms of the joint observational law of the clusters. A `NonIdentifiedEffect` exposes `.witness`, the hedge for the query. [Anand et al., Theorems 1 and 6](https://doi.org/10.1609/aaai.v37i10.26435)

```python
from causal_graph_algorithms import (
    AcyclicDirectedBidirectedGraph, ClusterDAG, ClusterPartition, IdentifiedEffect,
    cluster_dag_is_compatible, cluster_m_separated, identify_cluster_causal_effect, project_cluster_dag,
)

micro = AcyclicDirectedBidirectedGraph.from_text("x1 -> m; m -> y; x2 <-> y")
partition = ClusterPartition({"X": ("x1", "x2"), "M": "m", "Y": "y"})
clustered = project_cluster_dag(micro, partition)
assert cluster_dag_is_compatible(micro, clustered)
manual = ClusterDAG.from_edges(partition, directed=(("X", "M"), ("M", "Y")), bidirected=(("X", "Y"),))
assert manual == clustered
assert not cluster_m_separated(manual, "X", "Y", given="M")
effect = identify_cluster_causal_effect(clustered, interventions="X", outcomes="Y")
assert isinstance(effect, IdentifiedEffect)
```

The AAAI regressions reproduce the change in identifiability across partitions and the rejected cyclic contraction. For Figure 1(c), they use the disjoint groups in the figure and caption. [Figure 1 and Figure 4 regressions](../../tests/python/test_cluster_dag.py)

### ALARM examples

The four panels in Anand–Hripcsak's Figure 2 give adjustment by `Z`, conditional front-door through `M`, nonidentification after the mediators are hidden, and adjustment by `Z2` and `INT` with finer prior knowledge. The regression checks all four graphical conclusions and compares the first two formulas with exact intervention laws in a synthetic finite SCM. The back-door expression derived from Figure 2(a) conditions on `PVS` as well as `Z` in the outcome term. [Published figure](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/eb13/12099438/d8d826b6cc49/4520f2.jpg) · [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC12099438/) · [Regression](../../tests/python/test_cluster_dag_amia.py)

## Query a cyclic cluster quotient

`CyclicClusterDAG` uses an acyclic variable-level DAG or ADMG and allows directed cycles between its clusters. An internal directed or bidirected edge projects to a loop of that type. A loop requires at least two variables in its block. A directed cycle of singleton clusters is also impossible. `project_cyclic_cluster_dag` constructs the quotient. `cyclic_cluster_dag_is_compatible` checks exact agreement with the quotient, including its loops. [Yvernes et al., NeurIPS 2025, Definition 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/69078488008b859a347ed36bc6531453-Paper-Conference.pdf#page=3) · [Proposition 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/69078488008b859a347ed36bc6531453-Paper-Conference.pdf#page=14)

```python
from causal_graph_algorithms import (
    ClusterPartition, DAG, check_cyclic_cluster_do_rule, cyclic_cluster_d_separated,
    project_cyclic_cluster_dag,
)

partition = ClusterPartition({"X": ("x1", "x2"), "Z": "z", "Y": "y"})
micro = DAG.from_text("x1 -> z -> y -> x2")
graph = project_cyclic_cluster_dag(micro, partition)
assert graph.directed == {("X", "Z"), ("Z", "Y"), ("Y", "X")}
assert not cyclic_cluster_d_separated(graph, "X", "Y", given="Z")
assert check_cyclic_cluster_do_rule(graph, 3, exchange="X", outcomes="Y", conditioned_on="Z")
```

`cyclic_cluster_d_separated` tests separation in every compatible variable-level graph. `check_cyclic_cluster_do_rule` tests one equality for pairwise disjoint `interventions` ($W$), `outcomes` ($Y$), `exchange` ($X$), and `conditioned_on` ($Z$). Each role is a set of whole clusters. Supply at least one outcome cluster and one exchange cluster.

| Rule | Equality when the check returns `True` |
| --- | --- |
| 1 | $P(y\mid do(w),x,z)=P(y\mid do(w),z)$ |
| 2 | $P(y\mid do(w),do(x),z)=P(y\mid do(w),x,z)$ |
| 3 | $P(y\mid do(w),do(x),z)=P(y\mid do(w),z)$ |

In the example, each compatible graph has one member of `X` upstream of `Z` and another downstream of `Y`. Rule 3 cuts incoming arrowheads only at the downstream member. The surviving path from `X` to `Y` is blocked by conditioning on `Z`. Both the ancestry calculation and the second cut are made at the variable level. The API tests the graphical premise for one step of the calculus. [Yvernes et al., Theorem 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/69078488008b859a347ed36bc6531453-Paper-Conference.pdf#page=7) · [Theorem 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/69078488008b859a347ed36bc6531453-Paper-Conference.pdf#page=8)

### Search and examples from the paper

For each compatible topological order, the search takes every allowed directed edge that goes forward and every allowed bidirected edge. A compatible graph is a subgraph of one of these candidates after members of each block are named in topological order. Adding edges preserves an active path for Rules 1 and 2 after their fixed cuts. For Rule 3, adding edges can also grow the ancestor set of `Z` after the `W` cut, so the second cut can remove fewer arrowheads. A connecting candidate establishes failure of the graphical premise. An acyclic quotient after ignoring loops needs only one candidate. Otherwise the number of orders can grow rapidly. `max_candidates` counts the orders examined, including orders that produce identical graphs. The limit defaults to 100,000, and the search raises `SearchBudgetExceeded` if it needs another order to reach a result. The search uses the supplied block sizes.

The regressions replay Figure 2(c,f), where the apparent connection in the unfolded graph would require a directed cycle in the variable-level graph, and Figure 8's separation across every compatible graph. Figure 4 checks that reducing block `A` from three members to two changes the separation result. [Paper figures](https://proceedings.neurips.cc/paper_files/paper/2025/file/69078488008b859a347ed36bc6531453-Paper-Conference.pdf) · [Regression](../../tests/python/test_cyclic_cluster_dag.py)

## Learn from an exact cluster CI oracle

The oracle accepts `CIStatement(left, right, given)` and returns `True` for conditional independence. Its three attributes are disjoint frozen sets of cluster labels. `cluster_ci_oracle(partition, micro_oracle)` adapts a variable-level oracle by expanding every queried cluster to all its members. The discovery methods assume a faithful micrograph, an admissible partition, and absence of selection bias. Both search conditioning sets globally. `max_queries` bounds distinct calls to the supplied oracle, and an attempt to exceed it raises `SearchBudgetExceeded` without a result.

Both results expose `separating_sets[(left, right)]`, which stores one smallest separator per nonadjacent pair. Partition order breaks ties and orders the two endpoints of each pair or triplet.

### CLOC with causal sufficiency

`learn_cloc` returns the skeleton and classifies each unshielded triplet using the recorded separator for its endpoints. The classification depends on whether the separator contains the common neighbor and, if it does not, whether adding that neighbor changes the CI answer. For multivariate partitions it orients the R0 proposals at singleton centers and R5 proposals at leaves of the learned cluster skeleton. The proposed leaf must be necessary for the observed change in independence when the selected clusters are added to the conditioning set. `orientation_candidates` records the checked proposals, the added conditioning clusters, and whether each proposal passed its guard. Undirected lines in this restricted output denote unresolved directions. With a partition of singletons, the function applies ordinary Meek closure and returns the usual CPDAG topology. [Anand et al., NeurIPS 2025, Algorithms 1–3](https://proceedings.neurips.cc/paper_files/paper/2025/file/7d998ff3e6ecce821986c9dd876be9bc-Paper-Conference.pdf#page=9)

```python
from causal_graph_algorithms import (
    ClusterPartition, DAG, Mark, cluster_ci_oracle, d_separated_sets, learn_cloc,
)

partition = ClusterPartition({"X": "x", "Z": ("z1", "z2"), "Y": "y", "W": "w"})
micro = DAG.from_text("x -> z1; y -> z1; z2 -> w")

def micro_ci(statement):
    return d_separated_sets(micro, statement.left, statement.right, statement.given)

result = learn_cloc(partition, cluster_ci_oracle(partition, micro_ci))
assert result.graph.edge("X", "Z") == (Mark.TAIL, Mark.TAIL)
assert any(proposal.rule == "R0" and not proposal.applied for proposal in result.orientation_candidates)
```

Here, conditioning on `Z` opens the collider at `z1`. The R0 proposal stays unresolved because `Z` contains multiple variables. In `test_r0_paper_inference_can_point_against_an_admissible_cluster_dag`, the dependence comes from a collider outside the tested triplet, and the proposed direction would reverse the true cross-cluster arrow. The separate R5 regression also gives a reversed proposal via an outside path. Both proposals stay unresolved. [Published rules](https://proceedings.neurips.cc/paper_files/paper/2025/file/7d998ff3e6ecce821986c9dd876be9bc-Paper-Conference.pdf#page=9) · [Figure and rule regressions](../../tests/python/test_cluster_cloc.py)

### LC-CLOC with latent confounding

`learn_lccloc` returns the exact CI skeleton and unshielded AR1–AR3 contrasts. It classifies each triplet using every inclusion-minimal separator of its endpoints, even when some of those separators are larger than the one in `separating_sets`. `independence_arcs` records the observed CI classification when it agrees across all these separators. `ambiguous_triplets` gives the set of classifications when they differ. These fields summarize the contrasts, and `separating_sets` still gives the first smallest separator. An observed contrast can come from a path outside the named triplet. The available orientations are the R0 arrowheads at singleton centers with an agreed conditional contrast. Other endpoints retain circles. [Technical report R-149, Definitions 2.1 and 3.3 and Algorithm 1](https://causalai.net/r149.pdf) · [Anand et al., NeurIPS 2026](https://openreview.net/forum?id=SoPlIu3TgX)

```python
from causal_graph_algorithms import ClusterPartition, DAG, SeparationCIOracle, cluster_ci_oracle, learn_lccloc

partition = ClusterPartition({"A": "a", "B": ("b1", "b2"), "C": "c", "D": "d"})
micro = DAG.from_text("a -> b1; b1 -> d; d -> c; b2 -> c")
result = learn_lccloc(partition, cluster_ci_oracle(partition, SeparationCIOracle(micro)))
assert result.separating_sets["A", "C"] == ("B",)
assert result.ambiguous_triplets["A", "B", "C"] == {
    "marginally_connecting", "never_connecting",
}
```

Here, `B` and `D` are both minimum-size separators of `A` and `C` and give different AR labels for `A–B–C`. In another regression, the observed CI contrasts and the marks after R0 meet the inputs to R1 in Algorithm 1. Its proposed direction `Z → Y` conflicts with micrograph ancestry, where the two singleton endpoints are nonancestors of each other. The implementation leaves this direction unresolved. Verifying the corresponding path-based arc in the full annotated graph is a separate question. [R-149, §4](https://causalai.net/r149.pdf#page=8) · [Figure and rule regressions](../../tests/python/test_cluster_lccloc.py)
