"""AST-based static linter enforcing 100% docstrings and Haskell-inspired strict typing invariants.

Checks across `src/`, `scripts/`, and `tests/`:
1. Module, class, and function docstrings must be present.
2. Every function parameter (except `self` and `cls`) must be documented in `Args:`.
3. Every function parameter and return type must have an explicit type annotation.
4. No usage of `Any`, `object`, `TYPE_CHECKING`, `typing.cast`, `vars`, `dir`, `globals`, or `locals`.
5. No usage of `getattr`, `setattr`, `hasattr`, `delattr`, `eval`, or `exec`.
6. No banned dunder attribute accesses (`__dict__`, `__class__`, `__bases__`, `__mro__`, etc.).
7. No `# type: ignore`, `# pragma: no cover`, or `# noqa` comments anywhere.
"""

from __future__ import annotations

import ast
import re
import sys
import tokenize
from collections.abc import Sequence
from pathlib import Path

FORBIDDEN_NAMES: set[str] = {
    "Any",
    "object",
    "TYPE_CHECKING",
    "cast",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "hasattr",
    "delattr",
    "eval",
    "exec",
    "globals",
    "locals",
}
FORBIDDEN_ATTRS: set[str] = {
    "__dict__",
    "__class__",
    "__bases__",
    "__mro__",
    "__subclasses__",
    "__array__",
    "__jax_array__",
    "__setattr__",
    "__getattribute__",
    "__getattr__",
    "__get__",
    "Any",
    "TYPE_CHECKING",
    "cast",
    "getattr",
    "setattr",
    "hasattr",
    "delattr",
    "vars",
    "dir",
    "eval",
    "exec",
    "globals",
    "locals",
}
FORBIDDEN_SRC_ONLY_ATTRS: set[str] = {
    "__orbax_state_type__",
}


def check_pyproject_mypy_config(pyproject_path: Path | None = None) -> list[str]:
    """Verify `pyproject.toml` does not suppress mypy error codes via `disable_error_code`.

    Args:
        pyproject_path: Optional path to `pyproject.toml` (defaults to repo root).

    Returns:
        List of error messages if `disable_error_code` is present.
    """
    target = pyproject_path if pyproject_path is not None else Path("pyproject.toml")
    if not target.exists():
        return []
    content = target.read_text(encoding="utf-8")
    if re.search(r"^\s*disable_error_code\s*=", content, flags=re.MULTILINE):
        return [f"{target}: Forbidden 'disable_error_code' in [tool.mypy]."]
    return []


def _extract_documented_args(docstring: str) -> set[str]:
    """Parse parameter names documented in a Google-style `Args:` section.

    Args:
        docstring: Raw docstring text of a function or method.

    Returns:
        Set of parameter names (without leading `*` or `**`) found in `Args:`.
    """
    documented: set[str] = set()
    in_args = False
    args_indent: int | None = None

    for line in docstring.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip(" "))
        if re.match(r"^Args:\s*$", stripped):
            in_args = True
            args_indent = indent
            continue
        if in_args:
            if (
                args_indent is not None
                and indent <= args_indent
                and stripped.endswith(":")
            ):
                in_args = False
                continue
            m = re.match(
                r"^\*{0,2}([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\([^)]*\))?\s*:", stripped
            )
            if m:
                documented.add(m.group(1))
    return documented


def _has_returns_section(docstring: str) -> bool:
    """Check whether a docstring includes a non-empty `Returns:` or `Yields:` section.

    Args:
        docstring: Raw docstring text of a function or method.

    Returns:
        True if `Returns:` or `Yields:` is present with a description.
    """
    return bool(
        re.search(r"^\s*(?:Returns|Yields):\s*\n\s+\S+", docstring, flags=re.MULTILINE)
    )


def _is_none_or_noreturn(annotation: ast.expr) -> bool:
    """Check whether a return annotation AST node represents `None` or `NoReturn`.

    Args:
        annotation: AST expression node for `node.returns`.

    Returns:
        True if the return annotation is `None` or `NoReturn`.
    """
    return (isinstance(annotation, ast.Constant) and annotation.value is None) or (
        isinstance(annotation, ast.Name) and annotation.id in ("None", "NoReturn")
    )


def _dunder_all_group_key(symbol: str) -> tuple[int, str]:
    """Compute Ruff `RUF022`-compatible isort group key `(case_group, symbol)` for `__all__`.

    Args:
        symbol: Exported symbol string in `__all__`.

    Returns:
        Tuple `(group_index, symbol)` grouping `ALL_CAPS`, `CamelCase`, and `snake_case`.
    """
    if symbol.isupper():
        return (0, symbol)
    if symbol[:1].isupper():
        return (1, symbol)
    return (2, symbol)


def _check_src_dunder_all(filepath: Path, tree: ast.Module) -> list[str]:
    """Verify that a `src/` module defines a sorted list of strings in `__all__`.

    Args:
        filepath: Path to the `src/` Python file.
        tree: Parsed AST module.

    Returns:
        List of error messages if `__all__` is missing or unsorted.
    """
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t0 = node.targets[0]
            if (
                isinstance(t0, ast.Name)
                and t0.id == "__all__"
                and isinstance(node.value, ast.List)
            ):
                items: list[str] = [
                    elt.value
                    for elt in node.value.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
                if items != sorted(items) and items != sorted(
                    items, key=_dunder_all_group_key
                ):
                    return [
                        f"{filepath}:{node.lineno}: '__all__' must be sorted alphabetically."
                    ]
                return []
    return [f"{filepath}:1: Source module in src/ must define '__all__'."]


def lint_file(filepath: Path, is_src: bool = False) -> list[str]:
    """Lint a single Python file for typing, reflection, pragma, and docstring violations.

    Args:
        filepath: Path to the Python file to inspect.
        is_src: Whether the file resides under `src/` (enables `__all__` and `Returns:` checks).

    Returns:
        List of formatted error messages for `filepath`.
    """
    source = filepath.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(filepath))
    errors: list[str] = []

    with filepath.open("rb") as f_bytes:
        for tok in tokenize.tokenize(f_bytes.readline):
            if tok.type == tokenize.COMMENT:
                if re.search(r"#\s*type:\s*ignore", tok.string):
                    errors.append(
                        f"{filepath}:{tok.start[0]}: Forbidden '# type: ignore' comment."
                    )
                if re.search(r"#\s*pragma:\s*no\s*cover", tok.string):
                    errors.append(
                        f"{filepath}:{tok.start[0]}: Forbidden '# pragma: no cover' comment."
                    )
                if re.search(r"#\s*noqa\b", tok.string):
                    errors.append(
                        f"{filepath}:{tok.start[0]}: Forbidden '# noqa' comment."
                    )

    if not ast.get_docstring(tree):
        errors.append(f"{filepath}:1: Missing module docstring.")

    if is_src:
        errors.extend(_check_src_dunder_all(filepath, tree))

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                errors.append(
                    f"{filepath}:{node.lineno}: Forbidden identifier '{node.id}'."
                )
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS or (
                is_src and node.attr in FORBIDDEN_SRC_ONLY_ATTRS
            ):
                errors.append(
                    f"{filepath}:{node.lineno}: Forbidden dunder or reflection attribute '{node.attr}'."
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in FORBIDDEN_NAMES:
                    errors.append(
                        f"{filepath}:{node.lineno}: Forbidden import '{alias.name}'."
                    )
        elif isinstance(node, ast.ClassDef):
            if not ast.get_docstring(node):
                errors.append(
                    f"{filepath}:{node.lineno}: Class '{node.name}' is missing a docstring."
                )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node)
            if not doc:
                errors.append(
                    f"{filepath}:{node.lineno}: Function '{node.name}' is missing a docstring."
                )
            if node.returns is None:
                errors.append(
                    f"{filepath}:{node.lineno}: Function '{node.name}' is missing a return type annotation."
                )
            elif (
                is_src
                and doc
                and not _is_none_or_noreturn(node.returns)
                and not _has_returns_section(doc)
            ):
                errors.append(
                    f"{filepath}:{node.lineno}: Function '{node.name}' with non-None return is missing Returns: section."
                )

            all_args = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)

            non_self_args = [a for a in all_args if a.arg not in ("self", "cls")]
            for arg in non_self_args:
                if arg.annotation is None:
                    errors.append(
                        f"{filepath}:{node.lineno}: Parameter '{arg.arg}' in '{node.name}' is missing a type annotation."
                    )

            if doc and non_self_args:
                doc_args = _extract_documented_args(doc)
                for arg in non_self_args:
                    if arg.arg not in doc_args:
                        errors.append(
                            f"{filepath}:{node.lineno}: Parameter '{arg.arg}' in '{node.name}' is missing from docstring Args: section."
                        )

    return errors


def lint_paths(paths: Sequence[Path]) -> list[str]:
    """Lint a sequence of files or directories.

    Args:
        paths: Sequence of file or directory `Path` objects to check.

    Returns:
        Aggregated list of error strings across all scanned Python files.
    """
    all_errors: list[str] = []
    for p in paths:
        if p.is_file() and p.suffix == ".py":
            is_src = "src" in p.parts
            all_errors.extend(lint_file(p, is_src=is_src))
        else:
            is_src_dir = "src" in p.parts or p.name == "src"
            for py_file in sorted(p.rglob("*.py")):
                all_errors.extend(lint_file(py_file, is_src=is_src_dir))
    return all_errors


def main(
    argv: Sequence[str] | None = None,
    pyproject_path: Path | None = None,
) -> int:
    """Run the typing and docstring linter from CLI arguments.

    Args:
        argv: Optional list of directory/file path strings (defaults to `["src", "scripts", "tests"]`).
        pyproject_path: Optional path to `pyproject.toml` to check for mypy error suppressions.

    Returns:
        `0` if all checks pass, `1` if any violation is detected.
    """
    target_strs = list(argv) if argv else ["src", "scripts", "tests"]
    target_paths = [Path(s) for s in target_strs if Path(s).exists()]
    errors = check_pyproject_mypy_config(pyproject_path) + lint_paths(target_paths)
    if errors:
        for err in errors:
            print(err)
        return 1
    print("Typing and docstring lint passed (100% compliant).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
