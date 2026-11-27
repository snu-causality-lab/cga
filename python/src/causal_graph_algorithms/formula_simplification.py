from __future__ import annotations

from ._validation import node_positions
from .directed_bidirected import AcyclicDirectedBidirectedGraph, DAG
from .errors import IdentificationDomainError
from .identification import IdentifiedEffect, _product, _summation, _topological_order
from .probability import Probability, ProbabilityExpression, Product, Ratio, Summation
from .separation import m_separated_sets


def _eliminate_bound_variable(
    graph: AcyclicDirectedBidirectedGraph | DAG,
    order: dict[str, int],
    factors: tuple[Probability, ...],
    variable: str,
) -> tuple[Probability, ...] | None:
    heads = [index for index, factor in enumerate(factors) if variable in factor.variables]
    if len(heads) != 1 or factors[heads[0]].variables != (variable,):
        return None

    head = heads[0]
    context = set(factors[head].conditioned_on)
    affected = sorted(
        (
            (index, factor)
            for index, factor in enumerate(factors)
            if variable in factor.conditioned_on
        ),
        key=lambda entry: min(order[label] for label in entry[1].variables),
    )
    rewritten: dict[int, Probability] = {}
    for index, factor in affected:
        given = tuple(label for label in factor.conditioned_on if label != variable)
        other_context = set(given)
        different = context ^ other_context
        if different and not m_separated_sets(
            graph, variable, different, given=context & other_context
        ):
            return None

        # Both contexts now give the same law of the bound variable. The
        # chain rule swaps P(y | given) P(A | y, given) into the emitted
        # P(A | given) and the posterior P(y | A, given) carried forward.
        rewritten[index] = Probability(factor.variables, given)
        context = other_context.union(factor.variables)

    # After all factors mentioning the bound variable have been processed,
    # summing its remaining conditional probability contributes one.
    return tuple(
        rewritten.get(index, factor)
        for index, factor in enumerate(factors)
        if index != head
    )


def _simplify_sum(
    graph: AcyclicDirectedBidirectedGraph | DAG,
    order: dict[str, int],
    summation: Summation,
) -> ProbabilityExpression:
    body = summation.body
    pending = [body]
    atoms: list[Probability] = []
    while pending:
        term = pending.pop()
        if isinstance(term, Product):
            pending.extend(reversed(term.factors))
            continue
        if not isinstance(term, Probability) or term.interventions or term.conditioned_values:
            return summation
        atoms.append(term)

    factors = tuple(atoms)
    free = body.free_variables
    variables = list(summation.variables)
    while variables:
        for variable in variables:
            rewritten = _eliminate_bound_variable(graph, order, factors, variable)
            if rewritten is None:
                continue

            remaining = free - {variable}
            # Preserve the interface of the body, including the other binders.
            if _product(rewritten).free_variables != remaining:
                continue
            factors = rewritten
            free = remaining
            variables.remove(variable)
            break
        else:
            break

    if len(variables) == len(summation.variables):
        return summation
    return _summation(tuple(variables), _product(factors))


def _children(expression: ProbabilityExpression) -> tuple[ProbabilityExpression, ...]:
    if isinstance(expression, Product):
        return expression.factors
    if isinstance(expression, Summation):
        return (expression.body,)
    if isinstance(expression, Ratio):
        return (expression.numerator, expression.denominator)
    return ()


def simplify_identification_formula(result: IdentifiedEffect) -> ProbabilityExpression:
    """Remove supported sums from an ordinary ID result.

    This postprocessing uses the graph attached to ``result`` and assumes a
    strictly positive finite observational joint compatible with that graph.
    It applies a restricted form of Tikka and Karvanen's (2017) simplification
    at sums of ordinary probability products. The ID result is immutable.
    """
    if not isinstance(result, IdentifiedEffect):
        raise IdentificationDomainError(
            "formula simplification requires an IdentifiedEffect from ordinary ID"
        )

    order = node_positions(_topological_order(result.graph.topology))
    replacements: dict[int, ProbabilityExpression] = {}
    pending = [(result.formula, False)]
    while pending:
        expression, ready = pending.pop()
        if id(expression) in replacements:
            continue
        children = _children(expression)
        if children and not ready:
            pending.append((expression, True))
            pending.extend((child, False) for child in reversed(children))
            continue

        rewritten = tuple(replacements[id(child)] for child in children)
        unchanged = all(old is new for old, new in zip(children, rewritten, strict=True))
        if isinstance(expression, Summation):
            current = expression if unchanged else Summation(expression.variables, rewritten[0])
            replacements[id(expression)] = _simplify_sum(result.graph, order, current)
        elif not unchanged and isinstance(expression, Product):
            replacements[id(expression)] = Product(rewritten)
        elif not unchanged and isinstance(expression, Ratio):
            replacements[id(expression)] = Ratio(rewritten[0], rewritten[1])
        else:
            replacements[id(expression)] = expression

    return replacements[id(result.formula)]
