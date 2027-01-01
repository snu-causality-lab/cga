# Paper implementation reviews

Read each row as a dated check of its stated edition and scope. For
the source arguments and Lean results, follow the linked OCS paper record
where one exists. For earlier implementation reviews, see
[Data fusion and identification extensions](DATA_FUSION.md#review-history).

## Incremental source checks

The [Markdown review table](../fact-checks.tsv) pairs each guide with its
edition, implementation revision, scope and finding. It records the exact
document and local input hashes, reviewer model, effort and runner version.
The historical rows below retain their original edition labels. The June
2018 report cited there as R-29 carries [R-29-L](https://causalai.net/r29.pdf)
on its title page. The 2026-10-25 revision in the Jung–Park–Lee row is
an [AI proposal awaiting author review](https://www.sanghacklee.me/publications/).
The [sequential adjustment guide](SEQUENTIAL_ADJUSTMENT.md) explains which
criterion CGA uses.

With OCS checked out beside CGA as `open-causal-science`, run these commands
from CGA to list changes or inspect one guide. Adjust the checkout path if needed.

```sh
python3 ../open-causal-science/scripts/review-status.py --repo .
python3 ../open-causal-science/scripts/review-status.py --repo . --show docs/QUICKSTART.md
```

Use `--model MODEL_ID` for a specific reviewer or `--source URL FILE` for a
local copy of an external source. Copy the URL before `#sha256=` from the
table. A URL without a digest records a citation only. The script reads
local files and lists changed documents, changed inputs and open questions.
`corrected` means the review led to an edit in CGA. Reuse unchanged findings
within their recorded scope. A source comparison does not rerun the tests.
After a manual review, use `--fingerprint README.md`
with the same command to obtain the two hashes for that document. Update
the evidence and reviewer fields with the hashes.

## Review history

The 2026-12-19 reviews refer to [CGA `0c0da71`](https://github.com/snu-causality-lab/cga/tree/0c0da71aff2d6f2bc4fed66a0b18a62987f1417c). The Correa et al. 2019 and Kivva et al. 2023 rows also link to exact regressions added on 2026-12-27 at [CGA `3664583`](https://github.com/snu-causality-lab/cga/tree/3664583c35c40d7d8ec2446bcfe66e5b4dae38d0).
Relative links lead to regressions in the checkout you are reading. OCS
`main` links lead to the current paper records.

| Paper | Reviewed | Checked edition | Implementation scope | Model ID | Effort | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Runge | 2026-12-19 | [arXiv:2102.10324v4](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/runge-2021-o-set.md#review-history) | Algorithm C.1, Theorem 3, Figure S1, Appendix B.10 and the fixed-S API convention. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_runge_sufficiency_defects.py) |
| Smucler–Sapienza–Rotnitzky | 2026-12-19 | [arXiv:2004.10521v3](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/smucler-et-al-2022-adjustment-efficiency-graph.md#review-history) | Figures 1–5, literal separator and minimum-cost controls for Algorithms 1–3. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_smucler_adjustment.py) |
| Witte et al. | 2026-12-19 | [JMLR 21(246)](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/witte-et-al-2020-efficient-adjustment.md#review-history) | Figures 2B/F, adjustment existence, projected arrows and printed boxes. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_adjustment_paper_figures.py) |
| Henckel et al. | 2026-12-19 | [arXiv:1907.02435v2 and JRSS B 84(2)](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/henckel-et-al-2022-dag-o-set.md#review-history) | Table 2 exact variances, Algorithm 1 pruning and the scope of Example 3.11/journal Example 5. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_dag_adjustment.py) |
| Shpitser–Pearl | 2026-12-19 | [AAAI 2006 joint ID](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/shpitser-pearl-2006-joint-id.md#review-history) | Corollary 3 and the exact-query decision when a strict subquery fails. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_identification_contract.py) |
| Shpitser–Pearl | 2026-12-19 | [UAI 2006 conditional ID](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/shpitser-pearl-2006-conditional-idc.md#review-history) | Figure 1(a), Corollary 2 and the supported Rule 2 exchange. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_conditional_identification_contract.py) |
| Shpitser | 2026-12-19 | [arXiv:2307.03750v1](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/shpitser-2023-id-failure.md#review-history) | Figure 1 and a positive strict-subquery counterpair. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_identification_contract.py) |
| Jaber et al. | 2026-12-19 | [May 2022 R-86](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/jaber-et-al-2022-marginal-idp.md#review-history) | Theorem 5, Figures 4–5 and the scope of Appendix E Propositions 6–7. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_pag_conditional_identification.py) |
| Jaber–Zhang–Bareinboim | 2026-12-19 | [ICML 2019 and R-42](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/jaber-zhang-bareinboim-2019-idp.md#review-history) | Possible-child region formulation and Figure 2 expression, compared with the R-86 procedure used by CGA. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_pag_identification_contract.py) |
| Kivva et al. | 2026-12-19 | [UAI 2022 proceedings](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/kivva-et-al-2022-general-identifiability.md#review-history) | Example 2 target probabilities and the failed strict-positivity premise. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_generalized_identification_contract.py) |
| Kivva–Etesami–Kiyavash | 2026-12-19 | [UAI 2023 proceedings](https://proceedings.mlr.press/v216/kivva23a.html) | Algorithm 1's complementary cut misses a valid singleton exchange on a strictly positive model. Figure 2's cancellation was checked separately. | `gpt-6.2-sol` | `ultra` | [Positive counterpair regression](https://github.com/snu-causality-lab/cga/blob/3664583c35c40d7d8ec2446bcfe66e5b4dae38d0/tests/python/test_conditional_generalized_identification.py) |
| Lee–Correa–Bareinboim | 2026-12-19 | [UAI 2019 and July 2022 R-46/R-46e](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/lee-correa-bareinboim-2019-gid.md#review-history) | Figure 2 caption/prose comparison, positive nonidentification controls and the distinction in positivity premises. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_generalized_identification_contract.py) |
| Jung–Park–Lee | 2026-12-19 | [NeurIPS 2024 and 2026-10-25 author correction](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/jung-park-lee-2024-sequential-adjustment.md#review-history) | Definition 7, Equation (11), Algorithm 1, Definition 9 and S.2. Future-clamped chain and author example. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_sequential_adjustment.py) |
| Jung–Tian–Bareinboim | 2026-12-19 | [NeurIPS 2024 proceedings](https://doi.org/10.52202/079017-0208) | Algorithm 1 and Equation (4). Verified run membership of consecutive district blocks and the final-block count for the singleton compiler. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_tian_uca_contract.py) |
| Li et al. | 2026-12-19 | [NeurIPS 2025 proceedings](https://doi.org/10.52202/085713-4146) | Theorems 3–5 and Algorithm 1, empty R1 and the Appendix D.4 collider example. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_lsas_selection.py) |
| Bareinboim–Tian | 2026-12-19 | [AAAI 2015 and December 2014 R-445](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/bareinboim-tian-2015-selection-recovery.md#review-history) | Figures 3–5. Positive selected-only RC routes and the indistinguishable positive laws in Figure 3(c). | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_selection_recovery.py) |
| Correa–Tian–Bareinboim | 2026-12-19 | [AAAI 2019 and November 2018 R-38](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/correa-tian-bareinboim-2019-selection-identification.md#review-history) | Figure 2(b), Algorithms 2–3, and the external-margin example where IDSB stops and adjustment succeeds. | `gpt-6.2-sol` | `ultra` | [External-margin regression](https://github.com/snu-causality-lab/cga/blob/3664583c35c40d7d8ec2446bcfe66e5b4dae38d0/tests/python/test_external_selection_recovery.py) |
| LaPlante–Perković | 2026-12-19 | [AISTATS 2024 proceedings](https://proceedings.mlr.press/v238/laplante24a.html) | Definitions 1–2, Theorems 3 and 5(a), and the two Figure 2(a) conditioning cases. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_conditional_mpdag_paper_examples.py) |
| Perković | 2026-12-19 | [UAI 2020 proceedings and supplement](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/perkovic-2020-partial-causal-order.md#review-history) | Algorithm 1 and Figure 4(a). The full-component test gives the expected bucket order in the effect query. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_conditional_mpdag_paper_examples.py) |
| Guo–Perković | 2026-12-19 | [AISTATS 2021 proceedings and supplement](https://proceedings.mlr.press/v130/guo21c.html) | Theorems 1–2 and Figure 2. Independent enumeration of seven DAGs and three disjoint effect classes, with exact Gaussian slopes separating the classes. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_conditional_mpdag_paper_examples.py) |
| Richardson et al. | 2026-12-19 | [arXiv:1701.06686v6](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/richardson-et-al-2023-nested-markov.md#review-history) | Figure 3 and graphical fixing. Among six orders for fixing `{1,2,3}`, the three valid orders put 3 before 2. The regression checks all three valid orders and rejection of 2 as the first vertex. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_cadmg_fixing.py) |
| Van der Zander–Liśkiewicz–Textor | 2026-12-19 | [arXiv:1803.00116v3 and 2023 corrigendum](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/van-der-zander-et-al-2019-ancestral-graphs.md#review-history) | Figure 5's ordinary and required-vertex minimal separators, and the corrigendum's augmentation cost scope. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_separator_search.py) |
| Correa–Tian–Bareinboim | 2026-12-19 | [AAAI 2018 and author report R-29](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/correa-tian-bareinboim-2018-selection-adjustment.md#review-history) | Definitions 8–9 and Figure 2. Checked the proper-path condition for joint treatments and independently evaluated the four finite recovery values. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_selection_recovery.py) |
| Richardson–Spirtes | 2026-12-19 | [Annals of Statistics 30(4)](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/richardson-spirtes-2002-ancestral-graphs.md#review-history) | Section 3.4 and Figure 9. Checked that every legal conditioning set leaves the missing-adjacency pair connected and that both displayed graphs have empty singleton separation signatures. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_separation_contract.py) |
| Ali–Richardson–Spirtes | 2026-12-19 | [Annals of Statistics 37(5B)](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/ali-richardson-spirtes-2009-mag-equivalence.md#review-history) | Proposition 3.6, Theorem 3.7 and Figures 4 and 6. Compared all singleton separation signatures and checked the Figure 4 order-one collider and Figure 6 discriminating-path distinction. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_mag_equivalence_contract.py) |
| Evans | 2026-12-19 | [arXiv:1408.1809v2](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/evans-2016-margins-of-bayesian-networks.md#review-history) | Checked the pairwise projection against the finite reference cases. Keeping only pairwise edges loses the distinction between Figure 12’s two mDAG models. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_projection_contract.py) |
| Tian | 2026-12-19 | [UAI 2004, arXiv:1207.4161v1](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/tian-2004-conditional-effects.md#review-history) | Compared the conditional query with IDC and checked the documented proof and replay scope for Tian’s procedure. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_conditional_identification_contract.py) |
| Zhang | 2026-12-19 | [JMLR 9, pp. 1437–1474](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/zhang-2008-causal-reasoning.md#review-history) | Definition 8, Figure 6 and Lemma 9. The collider-path parent condition applies to interior vertices. A positive MAG and a one-edge negative control distinguish the parent condition from adjacency. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_causal_pag_visibility_contract.py) |
| Wang–Du–Zhou | 2026-12-19 | [ICML 2025 proceedings](https://proceedings.mlr.press/v267/wang25y.html) | Figure 1 and Algorithm 1. Independent enumeration found 30 class members, including 10 satisfying the illustrated constraint. Theorem 3 bounds average cost over outputs. | `gpt-6.2-sol` | `ultra` | [Regression](../../tests/python/test_mag_listing_contract.py) |
