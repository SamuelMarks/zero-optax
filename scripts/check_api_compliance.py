"""Compare public callable API exports between `ml-ecosystem-snapshots` (`v0.0.11`), reference `optax`, and `zero_optax`."""

from __future__ import annotations

import importlib
import inspect
import os
from types import ModuleType

os.environ.setdefault("ML_SNAPSHOTS_OFFLINE", "1")

from ml_ecosystem_snapshots import load_op_schema_catalog
from ml_switcheroo_types import Ok

import zero_optax
from scripts.check_compliance import (
    _hydrate_proven_snapshot,
    _resolve_default_snapshot_path,
)


def resolve_reference_optax(module_name: str = "optax") -> ModuleType:
    """Import reference `optax` if installed in the active environment, falling back to `zero_optax`.

    Args:
        module_name: Target reference package name to import (defaults to `'optax'`).

    Returns:
        Imported reference `ModuleType` or `zero_optax` when reference `optax` is absent.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return zero_optax


def get_public_api(module: ModuleType) -> set[str]:
    """Return all public functions and classes exposed on `module`.

    Args:
        module: Imported Python module to inspect.

    Returns:
        Set of public function and class names defined on `module`.
    """
    public_api: set[str] = set()
    for name, obj in inspect.getmembers(module):
        if not name.startswith("_") and (
            inspect.isfunction(obj) or inspect.isclass(obj)
        ):
            public_api.add(name)
    return public_api


def get_snapshot_root_symbols(
    snapshot_name: str = "optax_v0.2.9.json",
) -> set[str]:
    """Load all root `optax.<symbol>` public names from `ml-ecosystem-snapshots` (`optax_v0.2.9.json` + `optax_ops.json`).

    Args:
        snapshot_name: Snapshot filename in `ml_ecosystem_snapshots`.

    Returns:
        Set of root `optax.<name>` symbols defined in the proven snapshot and op catalog.
    """
    symbols: set[str] = set()
    proven = _hydrate_proven_snapshot(
        _resolve_default_snapshot_path(snapshot_name=snapshot_name)
    )
    if proven is not None:
        for _cat_name, refs in proven.hydrated_categories:
            for ref in refs:
                for ep in (ref.api_path, *(ref.aliases or ())):
                    parts = ep.split(".")
                    if len(parts) == 2 and parts[0] == "optax":
                        symbols.add(parts[1])
    cat_res = load_op_schema_catalog("optax")
    if isinstance(cat_res, Ok):
        for op_name in cat_res.value:
            if op_name not in ("AdamUpdate", "SgdUpdate"):
                symbols.add(op_name)
    return symbols


def compute_snapshot_compliance(
    target_module: ModuleType = zero_optax,
    snapshot_name: str = "optax_v0.2.9.json",
) -> tuple[int, int, float, set[str]]:
    """Compute public root API parity between `ml-ecosystem-snapshots` (`v0.0.11`) and `target_module`.

    Args:
        target_module: Target framework module (defaults to `zero_optax`).
        snapshot_name: Snapshot filename in `ml_ecosystem_snapshots`.

    Returns:
        Tuple of `(total_snapshot_count, implemented_count, compliance_pct, missing_names)`.
    """
    snap_api = get_snapshot_root_symbols(snapshot_name)
    zero_optax_api = get_public_api(target_module)
    implemented = snap_api.intersection(zero_optax_api)
    total_snap = len(snap_api)
    missing = snap_api - zero_optax_api
    pct = (len(implemented) / total_snap * 100.0) if total_snap > 0 else 100.0
    return total_snap, len(implemented), pct, missing


def compute_api_compliance(
    ref_module: ModuleType | None = None,
    target_module: ModuleType = zero_optax,
) -> tuple[int, int, float, set[str]]:
    """Compute public API overlap between `ref_module` and `target_module`.

    Args:
        ref_module: Optional reference framework module (defaults to `resolve_reference_optax()`).
        target_module: Target framework module (defaults to `zero_optax`).

    Returns:
        Tuple of `(total_ref_count, implemented_count, compliance_pct, missing_names)`.
    """
    resolved_ref = resolve_reference_optax() if ref_module is None else ref_module
    optax_api = get_public_api(resolved_ref)
    zero_optax_api = get_public_api(target_module)
    implemented = optax_api.intersection(zero_optax_api)
    total_optax = len(optax_api)
    missing = optax_api - zero_optax_api
    pct = (len(implemented) / total_optax * 100.0) if total_optax > 0 else 100.0
    return total_optax, len(implemented), pct, missing


def main() -> int:
    """Print API compliance summary against `ml-ecosystem-snapshots` (`v0.0.11`) and reference `optax`.

    Returns:
        `0` when 100% of `ml-ecosystem-snapshots` symbols are implemented, `1` otherwise.
    """
    snap_total, snap_impl, snap_pct, snap_missing = compute_snapshot_compliance()
    total_optax, implemented_count, pct, _ = compute_api_compliance()
    print(f"Snapshot v0.2.9 root API items: {snap_total} ({snap_pct:.2f}%)")
    print(f"Total optax API items: {total_optax}")
    print(f"Total zero_optax implemented items: {implemented_count}")
    print(f"Compliance: {pct:.2f}%")
    if snap_missing:
        print("Missing snapshot symbols:", ", ".join(sorted(snap_missing)))
        return 1
    assert snap_impl == snap_total
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
