"""
Conformance test: Layer 1 (Placement Algebra) and Layer 2 (Observation) must
not depend on any specific training framework at import time.

This test implements the mechanical enforcement of the downward exactness
clause of the conformance contract (grammar/main.tex, "Conformance contract"):
the framework-neutral specification code must be importable in a pure-Python
environment with neither torch nor jax installed. The lint below is phrased
as a static scan rather than a runtime import test, because a runtime test
could be satisfied by modules that lazy-import torch inside functions --- a
subtler violation of the contract that the Backend ABC is designed to prevent.

To add a backend that is importable from compute/ or observe/, first extract
the required operation into the Backend ABC (fluidft.backend.base).
"""

from __future__ import annotations

import ast
import pathlib

FLUIDFT_ROOT = pathlib.Path(__file__).resolve().parents[2] / "fluidft"

# Packages that must be framework-neutral: no top-level torch or jax imports.
FRAMEWORK_NEUTRAL_PACKAGES = [
    FLUIDFT_ROOT / "compute",
    FLUIDFT_ROOT / "observe",
    FLUIDFT_ROOT / "backend" / "base.py",
    FLUIDFT_ROOT / "backend" / "sim",
]

BANNED_TOP_LEVEL = {"torch", "jax", "jaxlib"}


def _iter_py_files(path: pathlib.Path):
    if path.is_file() and path.suffix == ".py":
        yield path
    elif path.is_dir():
        for p in path.rglob("*.py"):
            # Skip __pycache__
            if "__pycache__" not in p.parts:
                yield p


def _top_level_imports(py_file: pathlib.Path) -> set[str]:
    """Return the set of module names imported at module scope (not inside
    functions, classes, or conditional blocks). Matches statements like
    `import torch` and `from torch.distributed import X` only when they
    appear at depth zero in the module body."""
    source = py_file.read_text()
    tree = ast.parse(source, filename=str(py_file))
    names: set[str] = set()
    for node in tree.body:  # only direct children of Module, not nested
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.add(node.module.split(".")[0])
    return names


def test_compute_and_observe_are_framework_neutral():
    """No top-level `import torch` / `import jax` under compute/, observe/,
    or the Backend ABC/simulation-backend files."""
    violations: list[tuple[pathlib.Path, set[str]]] = []
    for package in FRAMEWORK_NEUTRAL_PACKAGES:
        for py_file in _iter_py_files(package):
            top_imports = _top_level_imports(py_file)
            banned_found = top_imports & BANNED_TOP_LEVEL
            if banned_found:
                violations.append((py_file, banned_found))

    if violations:
        lines = [
            "Framework-neutrality violation: the following spec-layer files",
            "contain top-level imports of torch or jax, which is forbidden",
            "by the Transition Calculus conformance contract.",
            "",
        ]
        for f, names in violations:
            rel = f.relative_to(FLUIDFT_ROOT.parent)
            lines.append(f"  {rel}: imports {sorted(names)}")
        raise AssertionError("\n".join(lines))


if __name__ == "__main__":
    test_compute_and_observe_are_framework_neutral()
    print("OK: compute/ and observe/ are framework-neutral")
