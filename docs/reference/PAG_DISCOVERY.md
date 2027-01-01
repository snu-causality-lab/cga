# Anchor constraints, candidate scores, and expert feedback

## Select anchors and seed nonancestry marks

`anchor_fci_graph_stage` takes an ordered variable list, a Boolean CI oracle, and disjoint anchor candidates and targets covering the list. Use the no-selection setting and supply background knowledge that no target is an ancestor of an anchor candidate. Pass `(anchor, target)` pairs from an external association screen, or let the function use marginal dependence from the oracle. The function uses a preliminary PC-stable skeleton and majority votes over distinct separating sets to select the associated candidates that participate in at least one unambiguous triple. [Ribeiro et al., 2024, §2.4.2 and Figure 1](https://doi.org/10.3389/fgene.2024.1436947) · [Colombo and Maathuis, §4.2](https://www.jmlr.org/papers/v15/colombo14a.html)

It reruns adjacency search on the targets and retained anchors. Conditioning pools for retained-anchor pairs contain only anchors. The result gives both skeletons, the screening votes, and an `EndpointMarkedGraph` with an arrowhead at the target on each surviving cross-group adjacency. The paper reverses the group numbers in the sentence describing that mark. Its nonancestry premise, edge-type list, and Figure 1 specify the target endpoint. The returned graph contains the seeded marks before the subsequent RFCI phases. [Regression](../../tests/python/test_anchor_fci.py) · [Authors' R implementation](https://github.com/adele/anchorFCI/blob/f9328d1403a742d92ca6e1e0a13015c6bc066570/R/anchorFCI.R)

```python
from causal_graph_algorithms import DAG, Mark, SeparationCIOracle, anchor_fci_graph_stage

micro = DAG.from_text("G -> X -> Y")
stage = anchor_fci_graph_stage(
    ("G", "X", "Y"), SeparationCIOracle(micro), anchor_candidates="G", targets=("X", "Y"),
)
assert stage.anchors == ("G",)
assert stage.graph.edge("G", "X") == (Mark.CIRCLE, Mark.ARROW)
```

## Score and rank supplied dcFCI candidates

`score_dc_fci_pag` accepts a `ClosedPAG` or a representative `MaximalAncestralGraph`. Supply the posterior probability of each conditional independence hypothesis given the data, keyed by pairwise `CIStatement`s. The score takes each probability for separation implied by the graph and its complement for connection. The result gives the Fréchet lower and upper bounds for their conjunction. `.point` is available when the bounds coincide. The full score uses all conditioning sizes by default. `max_conditioning_size` limits the scope of the conjunction. [Ribeiro and Heider, IEEE TPAMI 2026, Definition 2](https://doi.org/10.1109/TPAMI.2026.3694088) · [Authors' R implementation](https://github.com/adele/dcFCI/blob/a27c495acc28810a1e8e95878d535d90f82faaaf/R/score_utils.R)

`rank_dc_fci_candidates` keeps the pairwise relations on which the supplied candidates disagree, within the supplied evidence pool or `relevant_statements`. It ranks by the upper bound and retains the intervals, which can overlap. The function uses the supplied marginal probabilities. Interpreting them as probabilities conditioned on common hypotheses requires the paper's certainty premise or supplying evidence already conditioned on those hypotheses. For Figure 2(c), the displayed independence probabilities are `0.388` and `0.198`. Their complements give the lower bound `0.612 + 0.802 − 1 = 0.414`. The accepted manuscript reports `0.413`. Rounding the inputs and the bound separately could account for the difference. [Accepted manuscript, §IV-B and Figure 2](https://www.researchgate.net/publication/404992781_dcFCI_Robust_Causal_Discovery_Under_Latent_Confounding_Unfaithfulness_and_Mixed_Data) · [Figure regressions](../../tests/python/test_dcfci.py)

```python
from math import isclose

from causal_graph_algorithms import CIStatement, MaximalAncestralGraph, rank_dc_fci_candidates

connected = MaximalAncestralGraph.from_text("A -> B")
separate = MaximalAncestralGraph.from_text("A; B")
ranking = rank_dc_fci_candidates(
    {"connected": connected, "separate": separate}, {CIStatement("A", "B"): 0.8},
)
assert [label for label, _ in ranking] == ["separate", "connected"]
assert isclose(ranking[0][1].upper, 0.8)
```

## Update ancestral graph candidates from expert answers

An `AncestralExpertFeedback` report gives an ordered pair, one of four edge states, and a fixed accuracy. Given the true relation, each of the three incorrect responses has probability `(1 - accuracy) / 3`. `ancestral_relation_posterior` updates a pair prior, and `update_ancestral_graph_weights` uses the same likelihood to reweight a supplied finite graph prior under conditionally independent reports. `pool_ancestral_relation_probabilities` performs the paper's local logarithmic pool on a caller-supplied policy support. [da Silva et al., Information Sciences 2026](https://doi.org/10.1016/j.ins.2026.123816) · [Published version, §§4.1–4.2](https://aaltodoc.aalto.fi/server/api/core/bitstreams/53bb2a2b-053e-4f2c-90c8-7bcd5d442049/content#page=11) · [Authors' AGFN package](https://github.com/ML-FGV/agfn)

`rank_ancestral_expert_queries` orders eligible pairs by increasing expected posterior relation entropy. For the paper's fixed-accuracy objective it averages over the original pair prior, and uses previous reports on that pair in the posterior. A pair already known with certainty can rank first. Restrict `pairs` to the questions you want to consider. An update of zero total likelihood raises `AncestralExpertDomainError`. [Definition 4.2 and Algorithm 2](https://aaltodoc.aalto.fi/server/api/core/bitstreams/53bb2a2b-053e-4f2c-90c8-7bcd5d442049/content#page=13) · [Finite graph regressions](../../tests/python/test_ancestral_expert_feedback.py)

```python
from math import isclose

from causal_graph_algorithms import (
    AncestralExpertFeedback, AncestralGraph, AncestralRelation, update_ancestral_graph_weights,
)

graphs = tuple(AncestralGraph.from_text(edges) for edges in ("A -> B", "A <- B", "A <-> B", "A; B"))
feedback = AncestralExpertFeedback(("A", "B"), AncestralRelation.FORWARD, accuracy=0.7)
posterior = update_ancestral_graph_weights(graphs, (1, 2, 3, 4), (feedback,))
assert all(isclose(actual, weight / 16) for actual, weight in zip(posterior, (7, 2, 3, 4), strict=True))
```

## Orient endpoints under background knowledge

`orient_mag_background_knowledge` starts from a validated `ClosedPAG`. An entry `("D", "B"): Mark.TAIL` specifies the mark at `D` on the edge between `D` and `B`. The function applies R1–R18 to a working PMG and checks each inferred mark against every surviving member of the bounded MAG class. Its result gives the refined `EndpointMarkedGraph`, the source PAG, the number of compatible MAGs, and the rules that changed a mark. Inconsistent knowledge raises `PAGDomainError`. The rule closure may leave some invariant marks circular. [Wang, Du and Zhou, ICML 2025, §4 and Proposition 2](https://proceedings.mlr.press/v267/wang25y.html)

```python
from causal_graph_algorithms import ClosedPAG, Mark, MaximalAncestralGraph, orient_mag_background_knowledge

mag = MaximalAncestralGraph.from_text("D -> B; D -> C; B -> C; B -> A; C -> A")
pag = ClosedPAG.from_mag(mag)
result = orient_mag_background_knowledge(
    pag, endpoint_marks={("D", "B"): Mark.TAIL}, max_members=100
)
assert result.topology.edge("C", "A") == (Mark.TAIL, Mark.CIRCLE)
assert result.compatible_count == 10
assert 17 in result.applied_rules
```

The example reproduces Figure 8(a–b). Figure 8(c–d) triggers R18 and makes the edge between `A` and `B` bidirected. The tests independently enumerate endpoint completions and check ancestrality, maximality, and the full m-separation signature. Separate cases check the endpoint condition in R17, both branches of R18, and a chord that blocks R18. The unbridged branch requires at least one circle–circle body edge, following the definition cited in the paper. With a single body vertex and bidirected adjacent anchors, the tests give a compatible MAG with `A → B` where the wider reading would force `A ↔ B`. [Figure 8 and Proposition 2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25y/wang25y.pdf#page=8) · [Cited unbridged-path definition](https://arxiv.org/pdf/2407.15259#page=3) · [Regressions](../../tests/python/test_pag_background_knowledge.py)

Both this operation and [MAG experiment ranking](ACTIVE_DESIGN.md#rank-experiments-by-local-mag-marks) use `max_members` as a cap on the observational class before filtering. The `max_nodes` and `max_circle_endpoints` input guards default to 12 and 16. Exceeding a guard raises `SearchBudgetExceeded`; exceeding the class cap raises `MAGListingResourceLimitError`. These bounds control the admitted input size and stored member count. Individual calls can still perform exponential search.
