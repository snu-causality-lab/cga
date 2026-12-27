import itertools
from fractions import Fraction

import pytest

from causal_graph_algorithms import (
    DAG,
    IdentificationDomainError,
    NonIdentifiedEffect,
    Probability,
    Product,
    SearchBudgetExceeded,
    Summation,
    identify_causal_effect,
    latent_projection,
)
from causal_graph_algorithms.context_specific_identification import (
    ContextSpecificEffect,
    ContextSpecificIdentificationNotEstablished,
    identify_context_specific_causal_effect,
)
from tests.python.id_oracles import evaluate_probability_expression


# Mokhtarian et al., AISTATS 2022 Figure 3 and Example 5.
FIGURE_3 = DAG.from_text(
    "U1 --> X1; U1 --> X2; U2 --> X2; U2 --> Z1; U3 --> Z1; U3 --> Z2; "
    "X1 --> Z1 --> Y; X2 --> Z2 --> Y; T --> Z2; T --> Y"
)
FIGURE_3_OBSERVED = ("X1", "X2", "Z1", "Z2", "Y", "T")
FIGURE_3_LABELS = {(0,): (("Z1", "Y"),), (1,): (("X2", "Z2"),)}


def _figure_3_probability(assignment, intervention=()):
    """Positive binary mechanisms with exactly the pictured context deletions."""
    probabilities = {
        "X1": Fraction(1 + assignment["U1"], 4),
        "X2": Fraction(1 + assignment["U1"] + assignment["U2"], 5),
        "Z1": Fraction(1 + assignment["U2"] + assignment["U3"] + assignment["X1"], 6),
        "Z2": Fraction(1 + assignment["U3"] + assignment["T"]
                       + (1 - assignment["T"]) * assignment["X2"], 5),
        "Y": Fraction(1 + assignment["T"] + assignment["Z2"]
                      + assignment["T"] * assignment["Z1"], 5),
    }
    mass = Fraction(1, 16)  # U1, U2, U3 and T are independent fair roots.
    for label, probability in probabilities.items():
        if label not in intervention:
            mass *= probability if assignment[label] else 1 - probability
    return mass


def test_figure_3_mixture_matches_the_interventional_distribution():
    ordinary_id = identify_causal_effect(
        latent_projection(FIGURE_3, FIGURE_3_OBSERVED),
        interventions=("X1", "X2"), outcomes="Y",
    )
    assert isinstance(ordinary_id, NonIdentifiedEffect)
    result = identify_context_specific_causal_effect(
        FIGURE_3,
        observed=FIGURE_3_OBSERVED,
        control_domains={"T": (0, 1)},
        edge_labels=FIGURE_3_LABELS,
        interventions=("X1", "X2"),
        outcomes="Y",
    )
    assert isinstance(result, ContextSpecificEffect)
    assert tuple(term.assignment for term in result.branches) == ((("T", 0),), (("T", 1),))
    nodes = FIGURE_3_OBSERVED + ("U1", "U2", "U3")
    observed_joint = {
        observed: sum(
            _figure_3_probability(dict(zip(nodes, observed + latent, strict=True)))
            for latent in itertools.product((0, 1), repeat=3)
        )
        for observed in itertools.product((0, 1), repeat=6)
    }
    request = {"X1": 1, "X2": 0, "Y": 1}
    values = tuple(
        evaluate_probability_expression(
            term.formula,
            table=tuple(observed_joint.items()),
            node_labels=FIGURE_3_OBSERVED,
            environment={**request, **dict(term.assignment)},
        )
        for term in result.branches
    )
    direct = sum(
        _figure_3_probability(
            {**request, **dict(zip(("Z1", "Z2", "T", "U1", "U2", "U3"),
                                   remainder, strict=True))},
            intervention=("X1", "X2"),
        )
        for remainder in itertools.product((0, 1), repeat=6)
    )
    assert values == (Fraction(13, 50), Fraction(3, 5))
    assert sum(values) / 2 == direct == Fraction(43, 100)


def test_figure_4_reports_the_two_fixed_conditioning_events():
    # Example 7 points to Figure 3, but Figure 4 depicts these edges and labels.
    graph = DAG.from_text("U --> X --> Y; U --> Y; C --> X; C --> Y")
    result = identify_context_specific_causal_effect(
        graph,
        observed=("C", "X", "Y"),
        control_domains={"C": (0, 1)},
        edge_labels={(0,): (("U", "X"),), (1,): (("X", "Y"),)},
        interventions="X",
        outcomes="Y",
    )
    assert isinstance(result, ContextSpecificEffect)
    assert result.branches[0].formula == Probability(
        "Y", conditioned_on=("X", "C"), conditioned_values={"C": 0},
    )
    # The ID expression marginalizes X from its factorized conditional joint.
    assert result.branches[1].formula == Summation("X", Product((
        Probability("X", conditioned_on="C", conditioned_values={"C": 1}),
        Probability("Y", conditioned_on=("X", "C"), conditioned_values={"C": 1}),
    )))


def test_failure_reports_only_the_context_hedge_on_ocs_counterexample():
    # Sharing the mechanism of Y across contexts identifies the full effect
    # from P(Y | X, C=0), even though the C=1 conditional graph has a hedge.
    graph = DAG.from_text("C --> X --> Y; U --> X; U --> Y")
    result = identify_context_specific_causal_effect(
        graph,
        observed=("C", "X", "Y"),
        control_domains={"C": (0, 1)},
        edge_labels={(0,): (("U", "X"),)},
        interventions="X",
        outcomes="Y",
    )
    assert isinstance(result, ContextSpecificIdentificationNotEstablished)
    assert result.assignment == (("C", 1),)
    assert result.witness.roots == ("Y",)


def test_regularization_and_maximalization_use_only_a_childs_control_parents():
    graph = DAG.from_text("C --> X --> Y; U --> X; U --> Y; D --> Y")
    result = identify_context_specific_causal_effect(
        graph,
        observed=("C", "D", "X", "Y"),
        control_domains={"C": (0, 1), "D": (0, 1)},
        edge_labels={(0, 0): (("U", "X"),), (1, 0): (("U", "X"),)},
        interventions="X",
        outcomes="Y",
    )
    assert isinstance(result, ContextSpecificEffect)
    assert len(result.branches) == 4
    assert all(
        branch.formula == Probability(
            "Y", conditioned_on=("X", "C", "D"), conditioned_values=dict(branch.assignment),
        )
        for branch in result.branches
    )

    # A label on a child without a control parent deletes that edge in
    # every context, even if the caller states the label in just one.
    other_graph = DAG.from_text("U --> X --> Y; U --> Y; C")
    regularized = identify_context_specific_causal_effect(
        other_graph,
        observed=("C", "X", "Y"),
        control_domains={"C": (0, 1)},
        edge_labels={(0,): (("U", "X"),)},
        interventions="X",
        outcomes="Y",
    )
    assert isinstance(regularized, ContextSpecificEffect)
    assert len(regularized.branches) == 2


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"observed": ("X", "Y")}, "observed roots"),
        ({"control_domains": {"X": (0, 1)}}, "observed roots"),
        ({"control_domains": {"C": ()}}, "nonempty"),
        ({"control_domains": {"C": (0, 0)}}, "distinct"),
        ({"control_domains": {"C": (False, True)}}, "integer"),
        ({"edge_labels": {(2,): ()}}, "declared"),
        ({"edge_labels": {(0,): (("Y", "X"),)}}, "graph edges"),
        ({"edge_labels": {(0,): (("C", "X"),)}}, "exclude control"),
        ({"interventions": "C"}, "observed non-control"),
    ],
)
def test_invalid_context_queries_fail_closed(overrides, message):
    query = {
        "observed": ("C", "X", "Y"),
        "control_domains": {"C": (0, 1)},
        "edge_labels": {},
        "interventions": "X",
        "outcomes": "Y",
    }
    with pytest.raises(IdentificationDomainError, match=message):
        identify_context_specific_causal_effect(
            DAG.from_text("C --> X --> Y"), **(query | overrides),
        )


def test_context_limit_is_distinct_from_a_failed_context_id():
    with pytest.raises(SearchBudgetExceeded, match="max_contexts=1"):
        identify_context_specific_causal_effect(
            DAG.from_text("C --> X --> Y"),
            observed=("C", "X", "Y"),
            control_domains={"C": (0, 1)},
            edge_labels={},
            interventions="X",
            outcomes="Y",
            max_contexts=1,
        )
