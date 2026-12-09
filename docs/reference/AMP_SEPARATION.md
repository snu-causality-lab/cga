# AMP p-separation

`amp_p_separated` checks a pair of vertices of a validated `ChainGraph`.
`amp_p_separated_sets` accepts endpoint sets. Both endpoint sets must be
nonempty, and they and the conditioning set must be pairwise disjoint.

A trail follows adjacent vertices without revisiting a vertex. It is active
if all its interiors are active. An interior with at least one incoming
arrowhead and only an arrowhead or a line on the other incident edge is
active when it is conditioned on or has a directed descendant in the
conditioning set. Other interiors are active outside the conditioning
set. A conditioned interior between two lines is also active if it has
an unconditioned arrow parent. That parent can lie outside the trail.
[Levitz, Perlman and Madigan (2001), Definition 3.1](https://doi.org/10.1214/aos/1015345961) ·
[Corrected Table 2 (2003)](https://doi.org/10.1214/aos/1046294468)

```python
from causal_graph_algorithms import ChainGraph, EndpointMarkedGraph, amp_p_separated

flag = ChainGraph.from_graph(EndpointMarkedGraph.from_text("A --> B; B --- C"))
assert amp_p_separated(flag, "A", "C")
assert not amp_p_separated(flag, "A", "C", given=("B",))

line_with_parent = ChainGraph.from_graph(EndpointMarkedGraph.from_text(
    "A --- B; B --- C; D --> B"
))
assert not amp_p_separated(line_with_parent, "A", "C", given=("B",))
assert amp_p_separated(line_with_parent, "A", "C", given=("B", "D"))
```

The implementation checks trails directly. Its running time depends on the
number of candidate trails, which can grow factorially with graph size.
Open Causal Science verifies the interior activation rule and the flag
example in Lean. [OCS companion](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/levitz-et-al-2001-amp-p-separation.md)
