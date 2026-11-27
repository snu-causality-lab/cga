# Front-door adjustment in a DAG

`find_frontdoor_adjustment_set` finds the largest set satisfying the graphical
front-door criterion for disjoint, nonempty treatment and outcome sets. Use
`allowed` to restrict candidate mediators and `required` to enforce inclusion.
This implements Algorithms 1–2 of Wienöbst, van der Zander and Liśkiewicz
(AAAI 2024). [Proceedings](https://doi.org/10.1609/aaai.v38i18.30043) ·
[Extended version v4, §3](https://arxiv.org/html/2211.16468v4#S3)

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

Keep latent vertices such as `U` in the DAG and exclude them from `allowed`.
The DAG type stores topology. Omitting `allowed` makes every non-endpoint
vertex eligible, including any latent vertex. `required` defaults to the empty
set. Both constraint sets contain graph vertices, exclude the endpoints, and
satisfy `required ⊆ allowed`, using the default allowed set when omitted.

The finder returns a `frozenset` that contains every other admissible
front-door set. An empty `frozenset` is a valid result when no mediator is
needed and no nonempty set satisfies the constraints. `None` means no set
satisfies the front-door criterion within the given constraints.
`FrontdoorAdjustmentDomainError` reports a malformed query. The Boolean
validator returns `False` for a candidate that overlaps an endpoint or fails
the criterion. It raises `FrontdoorAdjustmentDomainError` for an unsupported
graph, invalid endpoints, or an unknown vertex.

The search first checks d-separation from treatments after cutting outgoing
arrows from treatments. It then prunes the remaining candidates with an arrival-state
search from the outcomes, enforcing d-separation from outcomes given treatments
after cutting the candidates' outgoing arrows. A final directed search checks
whether the remaining set intercepts every proper causal path. The graph passes
take `O(|V| + |E|)` time. [Algorithms 1–2 and Theorems 1–2](https://arxiv.org/html/2211.16468v4#S3)

The result answers the graphical front-door criterion in the supplied DAG.
Section 4 of the paper treats inclusion-minimal search separately.
