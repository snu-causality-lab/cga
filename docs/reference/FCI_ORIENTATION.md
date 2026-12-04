# Orienting an FCI skeleton

`orient_fci_skeleton(skeleton, separating_sets=...)` applies Zhang's
rules R0–R10 to a circle–circle skeleton. Supply a separating set for
every nonadjacent pair under the same underlying MAG. Pairs can be given
in either order. The function preserves the skeleton and returns raw
endpoint-marked topology. The caller establishes that the skeleton and
the separating sets are valid. [Zhang 2008, §§3–4](https://doi.org/10.1016/j.artint.2008.08.001)

```python
from causal_graph_algorithms import EndpointMarkedGraph, Mark, orient_fci_skeleton

skeleton = EndpointMarkedGraph.from_text("A o-o B; B o-o C")
pag = orient_fci_skeleton(skeleton, separating_sets={("A", "C"): ()})
assert pag.edge("A", "B") == (Mark.CIRCLE, Mark.ARROW)
```

Incomplete inputs and contradictory endpoint conclusions raise
`PAGDomainError`. Skeleton discovery, Possible-D-SEP, and statistical
CI testing are separate steps. For a supplied MAG, use
[`ClosedPAG.from_mag`](MAG_ENUMERATION.md).

Tests use literal path separation for the R5–R6 regressions. On four
vertices they compare closures from two separator choices with the
endpoint intersection of each independently enumerated MAG class.
[Tests](../../tests/python/test_fci_orientation.py)
