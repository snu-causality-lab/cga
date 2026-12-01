# CGA releases

`project.version` in [pyproject.toml](../pyproject.toml) is the Python
package version. The project is in its 0.x alpha series. Use a development
version such as `0.3.0.dev0` for work toward the next alpha. Give each
published wheel its own alpha version, such as `0.3.0a1`, and tag the
source commit with that version prefixed by `v`.
[Python version specifiers](https://packaging.python.org/en/latest/specifications/version-specifiers/)

The [GitHub Releases](https://github.com/snu-causality-lab/cga/releases)
page records the version history. Include the source commit and wheel
SHA-256, new APIs, and any change to supported inputs, defaults, or result
semantics. When a scientific correction changes the result for an existing
input, record the input, the corrected result, and the paper or erratum.

## Verify the wheel

From a clean checkout of the commit you intend to tag, run the
[test suite](../README.md#verification). Then, from the checkout root,
build the Python wheel and install it by local file path in a fresh virtual
environment. The file-path install records which archive was installed.

```sh
(
    set -eu
    cga_release_dir=$(mktemp -d)
    python -m pip wheel --no-deps --wheel-dir "$cga_release_dir" .
    python -m venv "$cga_release_dir/venv"

    set -- "$cga_release_dir"/causal_graph_algorithms-*.whl
    test "$#" -eq 1 && test -f "$1" || exit 1
    cga_wheel=$1
    "$cga_release_dir/venv/bin/python" -m pip install "$cga_wheel"
    "$cga_release_dir/venv/bin/python" -I tests/check_wheel_examples.py "$cga_wheel"
    printf 'Verified wheel: %s\n' "$cga_wheel"
)
```

The check matches the recorded archive SHA-256 to the supplied wheel and
compares the installed version and package source files with the checkout.
It runs the [Quickstart](QUICKSTART.md) and prints the verified wheel's SHA-256.
Upload that wheel to the release for its source tag.
