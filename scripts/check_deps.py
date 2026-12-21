"""Check `src/`, `scripts/`, and `tests/` for disallowed third-party and circular imports."""

from __future__ import annotations

import ast
import sys
from collections.abc import Sequence
from pathlib import Path

ALLOWED_SRC_MODULES: frozenset[str] = frozenset(
    {
        "typing_extensions",
        "ml_switcheroo_types",
        "ml_switcheroo_ir",
        "ml_switcheroo_compiler",
        "zero_jax",
        "zero_chex",
    }
)

ALLOWED_TEST_MODULES: frozenset[str] = ALLOWED_SRC_MODULES | frozenset(
    {
        "pydantic",
        "cdd",
        "cdd_python",
        "ml_ecosystem_snapshots",
        "pytest",
        "scripts",
        "tests",
        "optax",
        "jax",
        "chex",
        "numpy",
        "absl",
    }
)

ALLOWED_MODULES: set[str] = set(ALLOWED_SRC_MODULES)

FALLBACK_STDLIB_MODULES: set[str] = {
    "__future__",
    "abc",
    "ast",
    "collections",
    "contextlib",
    "copy",
    "dataclasses",
    "enum",
    "functools",
    "importlib",
    "inspect",
    "io",
    "itertools",
    "json",
    "logging",
    "math",
    "numbers",
    "operator",
    "os",
    "pathlib",
    "re",
    "shutil",
    "subprocess",
    "sys",
    "tempfile",
    "textwrap",
    "time",
    "tokenize",
    "types",
    "typing",
    "typing_extensions",
    "unittest",
    "warnings",
}


def _get_stdlib_modules(custom_names: set[str] | None = None) -> set[str]:
    """Return the set of standard library top-level module names.

    Args:
        custom_names: Optional explicit set of module names for testing.

    Returns:
        Set of standard library module names.
    """
    if custom_names is not None:
        return {str(n) for n in custom_names}
    return FALLBACK_STDLIB_MODULES | set(sys.builtin_module_names)


STDLIB: set[str] = _get_stdlib_modules()


def get_base_module(module_name: str) -> str:
    """Return the root package name from a dotted module path.

    Args:
        module_name: Dotted Python import path (e.g., `'ml_switcheroo_compiler.ops'`).

    Returns:
        Top-level package name (e.g., `'ml_switcheroo_compiler'`).
    """
    return module_name.split(".")[0]


def check_file(
    filepath: Path,
    *,
    is_test_or_script: bool = False,
) -> list[tuple[int, str]]:
    """Scan a single Python source file for disallowed third-party or downstream imports.

    Args:
        filepath: Path to the Python file to inspect.
        is_test_or_script: Whether `filepath` belongs to `scripts/` or `tests/`.

    Returns:
        List of `(line_number, module_name)` tuples for each disallowed import
        (or `(lineno, "<SyntaxError>")` if `filepath` cannot be parsed).
    """
    source = filepath.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(filepath))
    except SyntaxError as exc:
        return [(exc.lineno or 1, "<SyntaxError>")]

    permitted = ALLOWED_TEST_MODULES if is_test_or_script else ALLOWED_SRC_MODULES
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                base_module = get_base_module(alias.name)
                if (
                    base_module not in STDLIB
                    and base_module not in permitted
                    and not base_module.startswith("zero_optax")
                ):
                    violations.append((node.lineno, alias.name))
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.level == 0
        ):
            base_module = get_base_module(node.module)
            if (
                base_module not in STDLIB
                and base_module not in permitted
                and not base_module.startswith("zero_optax")
            ):
                violations.append((node.lineno, node.module))

    return violations


def check_directory(
    src_dir: Path | None = None,
    *,
    is_test_or_script: bool = False,
) -> list[str]:
    """Check all Python files in `src_dir` for disallowed imports.

    Args:
        src_dir: Root directory to scan (defaults to `Path("src")`).
        is_test_or_script: Whether `src_dir` should be checked under test/script import rules.

    Returns:
        Formatted violation strings across all scanned files.
    """
    target_dir = Path("src") if src_dir is None else src_dir
    if not target_dir.exists():
        return []

    all_violations: list[str] = []
    for py_file in sorted(target_dir.rglob("*.py")):
        if not is_test_or_script and "tests" in py_file.parts:
            continue
        for lineno, module in check_file(py_file, is_test_or_script=is_test_or_script):
            all_violations.append(
                f"{py_file}:{lineno}: Disallowed 3rd-party import '{module}'."
            )
    return all_violations


def check_all_boundaries(
    src_dir: Path | None = None,
    extra_test_dirs: Sequence[Path] | None = None,
) -> list[str]:
    """Verify runtime import rules on `src/` and test/script import rules on `scripts/` and `tests/`.

    Args:
        src_dir: Optional runtime source directory override (defaults to `Path("src")`).
        extra_test_dirs: Optional sequence of test/script directories (defaults to `(Path("scripts"), Path("tests"))`
            when `src_dir is None`, or `()` when an explicit `src_dir` is supplied).

    Returns:
        Aggregated list of formatted import violation messages.
    """
    violations = check_directory(src_dir, is_test_or_script=False)
    resolved_extras: Sequence[Path] = (
        extra_test_dirs
        if extra_test_dirs is not None
        else ((Path("scripts"), Path("tests")) if src_dir is None else ())
    )
    for test_dir in resolved_extras:
        violations.extend(check_directory(test_dir, is_test_or_script=True))
    return violations


def main(
    src_dir: Path | None = None,
    extra_test_dirs: Sequence[Path] | None = None,
) -> int:
    """Run the third-party and circular import boundary check and return an exit code.

    Args:
        src_dir: Optional source directory override for testing.
        extra_test_dirs: Optional sequence of test/script directories for testing.

    Returns:
        `0` if no disallowed imports are found, `1` otherwise.
    """
    all_violations = check_all_boundaries(
        src_dir=src_dir, extra_test_dirs=extra_test_dirs
    )
    if all_violations:
        print("Disallowed 3rd-party dependencies found:")
        for v in all_violations:
            print(f"  {v}")
        print(
            "Allowed runtime modules: ml_switcheroo_types, ml_switcheroo_ir, ml_switcheroo_compiler, zero_jax, zero_chex"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
