# Source selection for a counterfactual factor

`find_ctfidu_source` implements the source-selection step of CTFIDU. The caller
supplies an already formed factor with consistent value assignments. Pass its
primitive vertices as `district`. They must induce a nonempty
bidirected-connected subgraph in the supplied `DAG` or
`AcyclicDirectedBidirectedGraph`.
[Correa, Lee and Bareinboim (2021), Algorithm 1, lines 5–11](https://proceedings.neurips.cc/paper/2021/file/36bedb6eb7152f39b16328448942822b-Paper.pdf#page=8)

Supply the available regimes in order through `experiment_interventions`.
Each regime names the vertices set by a hard intervention as a label or an
iterable of labels. It denotes a joint kernel over the remaining vertices at
the intervention assignments. Use `()` as a regime to include observation.
A regime is admissible when its free vertices contain the district and a
valid fixing sequence reaches exactly that district. The Lean companion
proves this equivalence for the paper's source search on a supplied district.
[OCS proof record](https://github.com/snu-causality-lab/open-causal-science/blob/51af06a9f7e0691cbfcc7e9fee8f81c0be8d6f29/docs/papers/correa-lee-bareinboim-2021-counterfactual-identification.md#ctfidu-source-selection)

A `CTFIDUSource` gives the first admissible regime's zero-based
`source_index`, its hard `interventions` in graph vertex order, and a
`fixing_sequence`. The initial intervention graph removes arrows into the
fixed vertices and bidirected edges incident to them. It retains their
arrows to free vertices. The sequence is a graphical plan from that CADMG.
The caller supplies the kernel assumptions needed to evaluate the factor.
`None` means none of the supplied regimes reaches the district.
Malformed inputs raise `CounterfactualDomainError`.

See [CADMG and kernel fixing](PUBLISHED_IDENTIFICATION.md#conditional-admgs-and-tian-adjustment)
for applying a fixing sequence.

Figure 5(a) has the bow `X → Z`, `X ↔ Z`. The factor on `Z` in
equation (17) can use the source that intervenes on `X`. The factor on
`Y` can use observation.
[Figure 5(a) and equation (17)](https://proceedings.neurips.cc/paper/2021/file/36bedb6eb7152f39b16328448942822b-Paper.pdf#page=7)

```python
from causal_graph_algorithms import AcyclicDirectedBidirectedGraph, find_ctfidu_source

graph = AcyclicDirectedBidirectedGraph.from_text(
    "X --> Z; X <-> Z; X --> Y; Z --> Y"
)
assert find_ctfidu_source(graph, district="Z", experiment_interventions=[()]) is None

regimes = ((), ("X",))
z_source = find_ctfidu_source(graph, district="Z", experiment_interventions=regimes)
assert z_source is not None
assert z_source.source_index == 1
assert z_source.interventions == ("X",)
assert z_source.fixing_sequence == ("Y",)

y_source = find_ctfidu_source(graph, district="Y", experiment_interventions=regimes)
assert y_source is not None
assert y_source.source_index == 0
assert y_source.interventions == ()
```
