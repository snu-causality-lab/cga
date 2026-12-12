"""Exact interventions on supplied bipartite supports for cyclic models."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import InitVar, dataclass
from fractions import Fraction

from ._validation import node_positions, normalize_nodes, normalize_seeds, require_vertex
from .errors import GraphValidationError
from .separator_search import SearchBudgetExceeded


_TOKEN = object()


@dataclass(frozen=True, slots=True)
class MatchingInterventionOutcome:
    row: str
    matching_count: int


@dataclass(frozen=True, slots=True)
class MatchingInterventionState:
    """Compatible perfect matchings with one row outcome per intervention."""

    rows: tuple[str, ...]
    variables: tuple[str, ...]
    _matchings: tuple[tuple[str, ...], ...]
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("construct a matching intervention state with from_support")

    @classmethod
    def from_support(
        cls, rows: Iterable[str], admissible_rows: Mapping[str, str | Iterable[str]], *,
        max_states: int = 100_000,
    ) -> MatchingInterventionState:
        """Enumerate the admissible column-to-row perfect matchings.

        Supply the bipartite support of the ICA-adjusted system matrix
        ``I - W_ICA``. This is the combinatorial input in Sharifian et al.
        (2025), §4.2 and supplementary Appendix A.4.
        """
        if type(max_states) is not int or max_states < 1:
            raise GraphValidationError("max_states must be a positive integer")
        if not isinstance(admissible_rows, Mapping):
            raise GraphValidationError("supply one admissible row set per column variable")
        labels = normalize_nodes(rows)
        variables = normalize_nodes(admissible_rows)
        if len(labels) != len(variables):
            raise GraphValidationError("a matching support needs the same number of rows and columns")
        positions = node_positions(labels)
        supports = tuple(
            tuple(sorted(normalize_seeds(positions, admissible_rows[variable]), key=positions.__getitem__))
            for variable in variables
        )
        stack: list[tuple[tuple[str, ...], frozenset[str]]] = [((), frozenset())]
        states = 1
        matchings: list[tuple[str, ...]] = []
        while stack:
            partial, used = stack.pop()
            if len(partial) == len(variables):
                matchings.append(partial)
                continue
            for row in reversed(supports[len(partial)]):
                if row not in used:
                    states += 1
                    if states > max_states:
                        raise SearchBudgetExceeded(f"matching support exceeds max_states={max_states}")
                    stack.append(((*partial, row), used | {row}))
        if not matchings:
            raise GraphValidationError("the supplied support has no perfect matching")
        return cls(labels, variables, tuple(matchings), _token=_TOKEN)

    @property
    def matching_count(self) -> int:
        return len(self._matchings)

    def outcomes(self, variable: str) -> tuple[MatchingInterventionOutcome, ...]:
        """Return each possible row revelation and its posterior multiplicity."""
        index = self.variables.index(require_vertex(node_positions(self.variables), variable))
        counts = Counter(matching[index] for matching in self._matchings)
        return tuple(MatchingInterventionOutcome(row, counts[row]) for row in self.rows if row in counts)

    def expected_eliminations(self, variable: str) -> Fraction:
        """Expected number of eliminated matchings under a uniform prior."""
        count = self.matching_count
        return count - Fraction(sum(row.matching_count**2 for row in self.outcomes(variable)), count)

    def choose_intervention(self) -> str | None:
        """Choose the first maximum-gain column in the supplied order."""
        chosen = None
        gain = Fraction()
        for variable in self.variables:
            candidate_gain = self.expected_eliminations(variable)
            if candidate_gain > gain:
                chosen, gain = variable, candidate_gain
        return chosen

    def observe(self, variable: str, row: str) -> MatchingInterventionState:
        """Restrict the state to the observed column-to-row match."""
        index = self.variables.index(require_vertex(node_positions(self.variables), variable))
        require_vertex(node_positions(self.rows), row)
        compatible = tuple(matching for matching in self._matchings if matching[index] == row)
        if not compatible:
            raise GraphValidationError("the observed row is incompatible with the remaining matchings")
        return MatchingInterventionState(self.rows, self.variables, compatible, _token=_TOKEN)
