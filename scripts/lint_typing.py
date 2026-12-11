"""AST-based static typing and anti-reflection linter entry point for zero-optax."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.lint_typing_and_docs import main as _lint_main

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Delegate CLI execution to `scripts.lint_typing_and_docs.main`.

    Args:
        argv: Optional sequence of file or directory path strings to lint.

    Returns:
        Exit code `0` when 100% compliant, or `1` when violations exist.
    """
    return _lint_main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
