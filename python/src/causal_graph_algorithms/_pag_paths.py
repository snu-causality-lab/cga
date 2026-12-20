"""Literal simple connecting paths in partially marked graphs."""

from __future__ import annotations

from collections.abc import Callable

from .endpoint_marked import EndpointMarkedGraph, Mark


def _connecting_path(
    graph: EndpointMarkedGraph,
    left: frozenset[str],
    right: frozenset[str],
    given: frozenset[str],
    count_extension: Callable[[], None],
    *,
    possible: bool = False,
    first_edge: Callable[[str, str], bool] | None = None,
) -> tuple[str, ...]:
    if possible:
        ancestors = graph.possible_ancestors_reflexive(given)
    else:
        ancestors = graph.directed_ancestors_reflexive(given)
    marks: dict[str, dict[str, Mark]] = {node: {} for node in graph.nodes}
    for a, at_a, b, at_b in graph.edges:
        marks[a][b] = at_a
        marks[b][a] = at_b

    def open_triple(a: str, b: str, c: str) -> bool:
        near, far = marks[b][a], marks[b][c]
        if near is far is Mark.ARROW:
            return b in ancestors
        if Mark.TAIL in (near, far) or (near is far is Mark.CIRCLE and c not in marks[a]):
            return b not in given
        return possible

    for start in graph.nodes:
        if start not in left:
            continue
        path = [start]
        visited = {start}
        stack = [iter(marks[start])]
        while stack:
            following = next(stack[-1], None)
            if following is None:
                stack.pop()
                visited.remove(path.pop())
                continue
            if following in visited or following in left:
                continue
            count_extension()
            if len(path) == 1:
                if first_edge is not None and not first_edge(start, following):
                    continue
            elif not open_triple(path[-2], path[-1], following):
                continue
            if following in right:
                return (*path, following)
            path.append(following)
            visited.add(following)
            stack.append(iter(marks[following]))
    return ()
