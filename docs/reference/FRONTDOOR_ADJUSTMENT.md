# Front-door adjustment in a DAG

CGA implements constrained front-door search and validation on a DAG using
Algorithms 1–2 of Wienöbst, van der Zander and Liśkiewicz (AAAI 2024).
[Proceedings](https://doi.org/10.1609/aaai.v38i18.30043) ·
[Extended version v4, §3, Algorithms 1–2 and Theorems 1–2](https://arxiv.org/html/2211.16468v4#S3)

```python
from causal_graph_algorithms import (
    DAG,
    find_frontdoor_adjustment_set,
    frontdoor_adjustment_set_is_valid,
)

graph = DAG.from_text("U --> X; U --> Y; X --> M --> Y")
mediators = find_frontdoor_adjustment_set(
    graph, interventions="X", outcomes="Y", allowed={"M"}, required={"M"}
)
assert mediators == frozenset({"M"})
assert frontdoor_adjustment_set_is_valid(
    graph, interventions="X", outcomes="Y", adjustment=mediators
)
```

Pass a label or an iterable of labels for each vertex set. Both functions require
nonempty, disjoint treatment and outcome sets. Use `allowed` to restrict candidate
mediators and `required` to mandate inclusion. Keep latent vertices in the DAG
and exclude them from `allowed`.
By default, `allowed` contains all non-endpoint vertices, including latent ones,
and `required` is empty. Both constraint sets must contain only graph vertices
outside the endpoints, with `required ⊆ allowed`.

The finder returns the valid `frozenset` that contains every admissible front-door
set. `frozenset()` is a valid empty result. `None` means no valid set meets the
constraints. The validator returns `False` if a candidate overlaps an endpoint
or fails the criterion. Both functions raise `FrontdoorAdjustmentDomainError`
for unsupported graph types, invalid endpoints, or unknown vertices. The finder
also raises it for invalid constraint sets.

The search filters by d-separation from treatments after cutting outgoing
arrows from treatments. An arrival-state search from the outcomes prunes
candidates to enforce d-separation from outcomes given treatments after cutting
the candidates' outgoing arrows. A final directed search checks that the result
intercepts every proper causal path. These graph passes take `O(|V| + |E|)` time.
Inclusion-minimal search is a separate algorithm. [Extended version v4, §4](https://arxiv.org/html/2211.16468v4#S4)
