# Repository Guidelines

The [README](README.md) defines the supported operations and provides [test commands](README.md#verification). The Python package is under `python/src/causal_graph_algorithms/`, its tests are under `tests/python/`, and paper fixtures are under `tests/fixtures/papers/`.

The C headers are under `c/include/cga/`, implementations are under `c/src/`, and test programs are under `c/tests/`. Use the README's Make command for changes to the C library.

Add a focused failing regression before changing an implementation. For graph algorithms, compare against an independent definition-level implementation or small-graph enumeration. Preserve source citations and the mathematical interpretation of each checked result.
