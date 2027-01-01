# Contributing to CGA

Use the [algorithm guide](docs/CHOOSE_AN_ALGORITHM.md) to find the function for a task and its input and result types. Public Python imports are listed in [`__init__.py`](python/src/causal_graph_algorithms/__init__.py). The [Python tests](tests/python/) and [paper fixtures](tests/fixtures/papers/) show how those functions are exercised. The C library has separate directories for [headers](c/include/cga/), [implementation](c/src/), and [tests](c/tests/).

Before repeating a paper review, check the [CGA review history](docs/reference/PAPER_REVIEWS.md) and relevant
[OCS paper record](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/paper-checks.md).
Use the exact edition and scope, including the checked code revision for
implementation reviews. Reuse an existing review by the same model for
unchanged material. In the paper's guide, record the review date, edition,
scope, exact reported model ID, effort and evidence. Link a shared source
review from OCS. Keep separate links for the official publication and the
checked edition when they differ.

For Markdown fact checks, consult the [incremental review table and instructions](docs/reference/PAPER_REVIEWS.md#incremental-source-checks) first. Recheck changed claims, affected code and open questions. Update the table only after comparing the evidence.

Add a focused failing test before changing an implementation. For a graph algorithm, compare its result with the mathematical definition on small graphs or with an independent reference implementation. Keep the paper citation and the assumptions behind each expected result with the example.

From the repository root, use the virtual environment from the [installation steps](README.md#install). This example runs the tests for panels B and F of Figure 2 in Witte et al. (2020).

```sh
python -m pip install -e '.[test]'
python -m pytest tests/python/test_general_adjustment.py -k witte_figure_2
```

For C changes, start with `make test-c`. The [full test commands](README.md#verification) also compare C and Python results and run sanitizer checks. When changing a comparison with Lean, use the instructions for that example in the [Open Causal Science proof map](https://github.com/snu-causality-lab/open-causal-science/blob/main/docs/cga.md).
