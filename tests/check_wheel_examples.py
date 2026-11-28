"""Run the Quickstart against a wheel installed directly into this environment."""

import argparse
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import re
import tomllib
from zipfile import BadZipFile, ZipFile


_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = "causal_graph_algorithms"
_ENTRY_POINT = f"{_PACKAGE}/__init__.py"
_FENCE = re.compile(r"( {0,3})(`{3,}|~{3,})[ \t]*(.*)")


def _package_sources(package_dir: Path) -> dict[str, Path]:
    return {
        f"{_PACKAGE}/{path.relative_to(package_dir).as_posix()}": path
        for path in package_dir.rglob("*")
        if path.is_file() and _is_package_source(path.name)
    }


def _is_package_source(filename: str) -> bool:
    return filename.endswith(".py") or filename.rsplit("/", 1)[-1] == "py.typed"


def _installed_archive_sha256(provenance: str) -> str | None:
    direct_url = json.loads(provenance)
    if not isinstance(direct_url, dict):
        raise ValueError("invalid installed direct_url.json")
    archive = direct_url.get("archive_info")
    if not isinstance(archive, dict) or {"dir_info", "vcs_info"} & direct_url.keys():
        raise ValueError("install the wheel directly, using its file path")
    hashes = archive.get("hashes")
    if hashes is not None:
        if not isinstance(hashes, dict):
            raise ValueError("invalid hashes in installed direct_url.json")
        digest = hashes.get("sha256")
        return digest if isinstance(digest, str) else None
    # Older installers record a single hash in the original PEP 610 form.
    legacy = archive.get("hash")
    if isinstance(legacy, str) and legacy.startswith("sha256="):
        return legacy.removeprefix("sha256=")
    return None


def _verify_package_sources(wheel: Path, installed_package: Path) -> None:
    checkout = _package_sources(_ROOT / "python" / "src" / _PACKAGE)
    if not {_ENTRY_POINT, f"{_PACKAGE}/py.typed"} <= checkout.keys():
        raise ValueError("checkout package is missing __init__.py or py.typed")
    installed = _package_sources(installed_package)
    with ZipFile(wheel) as archive:
        wheel_paths = sorted(
            path for path in archive.namelist()
            if path.startswith(f"{_PACKAGE}/") and _is_package_source(path)
        )
        if wheel_paths != sorted(checkout):
            raise ValueError("wheel package source paths differ from this checkout")
        if installed.keys() != checkout.keys():
            raise ValueError("installed package source paths differ from the supplied wheel")
        for path in wheel_paths:
            expected = archive.read(path)
            if checkout[path].read_bytes() != expected:
                raise ValueError(f"wheel {path} differs from this checkout")
            if installed[path].read_bytes() != expected:
                raise ValueError(f"installed {path} differs from the supplied wheel")


def _verify_wheel(wheel: Path) -> tuple[str, str]:
    if wheel.suffix != ".whl" or not wheel.is_file():
        raise ValueError(f"expected an existing .whl file, got {wheel}")

    with (_ROOT / "pyproject.toml").open("rb") as config:
        project = tomllib.load(config).get("project", {})
    if not isinstance(project, dict):
        raise ValueError("pyproject.toml must contain a project table")
    name, version = project.get("name"), project.get("version")
    if not isinstance(name, str) or not isinstance(version, str) or not name or not version:
        raise ValueError("pyproject.toml must define the distribution name and version")
    try:
        installed = metadata.distribution(name)
    except metadata.PackageNotFoundError as error:
        raise ValueError(f"{name} is absent from this Python environment") from error
    if installed.version != version:
        raise ValueError(f"installed {name} is {installed.version}, checkout expects {version}")

    provenance = installed.read_text("direct_url.json")
    if provenance is None:
        raise ValueError("installed distribution has no direct_url.json. Install the wheel by file path")
    sha256 = _installed_archive_sha256(provenance)
    if sha256 is None:
        raise ValueError("installed wheel provenance has no SHA-256")
    with wheel.open("rb") as archive_file:
        if hashlib.file_digest(archive_file, "sha256").hexdigest() != sha256:
            raise ValueError("installed archive SHA-256 differs from the supplied wheel")

    entry = next((path for path in installed.files or () if path.as_posix() == _ENTRY_POINT), None)
    if entry is None:
        raise ValueError(f"installed distribution has no RECORD entry for {_ENTRY_POINT}")
    installed_file = installed.locate_file(entry)
    if not isinstance(installed_file, Path):
        raise ValueError("wheel package must be installed on the filesystem")
    installed_entry = installed_file.resolve()
    module = util.find_spec(_PACKAGE)
    if module is None or module.origin is None or Path(module.origin).resolve() != installed_entry:
        raise ValueError(f"{_PACKAGE} does not resolve to the installed wheel package")
    _verify_package_sources(wheel, installed_entry.parent)
    return version, sha256


def run_quickstart() -> int:
    """Execute the Quickstart's Python fences in document order and one namespace."""
    guide = _ROOT / "docs" / "QUICKSTART.md"
    examples: list[tuple[int, str]] = []
    fence = ""
    python_block = False
    for number, line in enumerate(guide.read_text(encoding="utf-8").splitlines(keepends=True), 1):
        match = _FENCE.fullmatch(line.rstrip("\n"))
        if not fence:
            if match:
                indent, fence, info = match.groups()
                python_block = info.lower().split(maxsplit=1)[:1] == ["python"]
                start = number + 1
                body: list[str] = []
        elif match and match[2].startswith(fence) and not match[3].strip():
            if python_block:
                source = "".join(body)
                if not source.strip():
                    raise ValueError(f"{guide.name}:{start} has an empty Python block")
                examples.append((start, source))
            fence = ""
        elif python_block:
            body.append(line.removeprefix(indent))
    if fence:
        raise ValueError(f"{guide.name}:{start - 1} has an unterminated code fence")
    if not examples:
        raise ValueError(f"{guide.name} has no fenced Python examples")

    namespace = {"__name__": "__main__", "__file__": str(guide)}
    for start, source in examples:
        exec(compile("\n" * (start - 1) + source, str(guide), "exec"), namespace)
    return len(examples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, help="wheel already installed by local file path")
    args = parser.parse_args()
    try:
        version, sha256 = _verify_wheel(args.wheel)
        count = run_quickstart()
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"Wheel check failed: {error}\n")
    print(f"Verified {args.wheel.name} ({version}) and ran {count} Quickstart Python blocks")
    print(f"Wheel SHA-256 {sha256}")


if __name__ == "__main__":
    main()
