# Soft-intervention equivalence and discovery

The routines take causal DAGs with any latent variables represented
explicitly. Pass the common observed labels as `observed`. Each routine
adds auxiliary F-roots, then uses the ancestral marginalization
routine to obtain a maximal ancestral graph (MAG) on the observed
vertices and the F-nodes. Use the MAG constructors to inspect one
augmentation and the equivalence predicates to compare two DAGs.

## Known controlled targets

`controlled_soft_intervention_mag(graph, observed=..., targets=...)`
implements the 2019 augmentation. Supply at least one target set. An
empty set denotes an observational regime. The function adds a root for
each distinct nonempty symmetric difference between target sets and
omits the isolated roots corresponding to empty differences, as in
Figure 2. `controlled_soft_intervention_markov_equivalent` uses the
same known targets for both DAGs.
[Kocaoglu et al. (2019), Definition 3](https://proceedings.neurips.cc/paper/2019/file/c3d96fbd5b1b45096ff04c04038fff5d-Paper.pdf#page=6) · [Theorem 2](https://proceedings.neurips.cc/paper/2019/file/c3d96fbd5b1b45096ff04c04038fff5d-Paper.pdf#page=7)

```python
from causal_graph_algorithms import DAG, controlled_soft_intervention_markov_equivalent

left = DAG.from_text("X --> Y")
right = DAG.from_text("Y --> X")
assert not controlled_soft_intervention_markov_equivalent(
    left, right, observed=("X", "Y"), targets=((), ("X",)),
)
```

## Candidate targets with mechanism labels

`psi_soft_intervention_mag(graph, observed=..., regimes=...)` takes a
nonempty ordered iterable of mappings. Each mapping states the proposed
target variables and their mechanism labels for that regime. An absent variable
keeps its original mechanism. Labels may be strings or integers, and
are compared only within each variable. The F-nodes correspond to all
pairs of distinct positions, so equal difference sets still have their
separate comparison nodes. `psi_markov_equivalent` matches positions
on both sides and returns `False` when the regime tuple lengths differ.
[Jaber et al. (2020), Definition 1](https://proceedings.neurips.cc/paper/2020/file/6cd9313ed34ef58bad3fdd504355e72c-Paper.pdf#page=4) · [Definition 4](https://proceedings.neurips.cc/paper/2020/file/6cd9313ed34ef58bad3fdd504355e72c-Paper.pdf#page=5) · [Theorem 1](https://proceedings.neurips.cc/paper/2020/file/6cd9313ed34ef58bad3fdd504355e72c-Paper.pdf#page=6)

```python
from causal_graph_algorithms import DAG, psi_markov_equivalent

graph = DAG.from_text("X --> Y")
assert not psi_markov_equivalent(
    graph, ({"X": 1}, {"X": 2}), graph, ({"X": 1}, {"X": 1}),
    observed=("X", "Y"),
)
```

Target names must be observed variables. F-node names are generated to
avoid collisions with graph labels. The equivalence routines use one
common name allocation for the candidate pair. The package evaluates
graphical equivalence for the supplied candidates and regime labels.

[Lean companion for known targets](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/kocaoglu-et-al-2019-controlled-soft-interventions.md) ·
[Lean companion for unknown targets](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/jaber-et-al-2020-unknown-soft-targets.md)

## Learn a Ψ-PAG from exact oracles

`learn_psi_fci` takes the observed labels in order, a CI oracle for one fixed
regime, an invariance oracle, and the number of regimes. The invariance oracle
receives `(i, j, y, given)` for zero-based regime positions `i < j` and returns
whether the conditional law of `y` given those observed variables agrees across
the two regimes. Use the paper's c-faithful soft-intervention setting without
selection bias. The oracles supply Boolean decisions. [Jaber et al. (2020), Algorithm 1 and Definition 7](https://proceedings.neurips.cc/paper/2020/file/6cd9313ed34ef58bad3fdd504355e72c-Paper.pdf#page=7)

```python
from causal_graph_algorithms import learn_psi_fci

# X causes Y, and only the mechanism of X differs between the two regimes.
def independent(statement):
    return False  # The only pair is marginally dependent in either regime.

def invariant(i, j, outcome, given):
    return outcome == "Y" and "X" in given

result = learn_psi_fci(
    ("X", "Y"), independent, invariant, regime_count=2,
)
(root,) = result.comparison_nodes
assert result.graph.directed_children(root) == {"X"}
assert result.graph.directed_children("X") == {"Y"}
```

The result gives the circle-marked skeleton, the graph after R0, and the final graph
after R+ and Zhang's R1–R4 and R8–R10. It records each comparison vertex's regime
pair and the first separating set for each removed adjacency. The conditioning
sets passed to both oracles contain observed labels only. The returned separating
sets also include comparison vertices as required by `InvToSep`. An outward edge
from a comparison vertex means adjacency in the augmented graph and may come
from an inducing path. [Jaber et al., Example 5](https://proceedings.neurips.cc/paper/2020/file/6cd9313ed34ef58bad3fdd504355e72c-Paper.pdf#page=6)

`max_queries` bounds combined oracle calls, and `max_pairs` bounds the number of
vertex pairs considered in the augmented graph. Exceeding either bound raises
`SearchBudgetExceeded`. The Figure 2 fixture checks all three graph stages using
d-separation in the latent DAG of Figure 1(a) and its explicit augmentation.
The two I-MAGs in Example 7 witness the variation of the remaining circles.
The general oracle interpretation uses Proposition 1's cross-regime equivalence
and completeness uses Lemma 1's I-MAG realizability statement. [Figure 2 and Theorems 2–3](https://proceedings.neurips.cc/paper/2020/file/6cd9313ed34ef58bad3fdd504355e72c-Paper.pdf#page=8) · [Executable tests](../../tests/python/test_psi_fci.py) · [OCS proof scope](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/papers/jaber-et-al-2020-unknown-soft-targets.md)
