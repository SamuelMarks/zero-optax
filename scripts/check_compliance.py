"""Verify API compliance against `SEMANTIC_PLAN.md`, `TODO_PLAN.md`, and `ml-ecosystem-snapshots` (`v0.0.11`)."""

from __future__ import annotations

import importlib
import inspect
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

os.environ.setdefault("ML_SNAPSHOTS_OFFLINE", "1")

from ml_ecosystem_snapshots import audit_module_sources, load_op_schema_catalog
from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path
from ml_ecosystem_snapshots.frameworks.optax import CANONICAL_OPTAX_OPS
from ml_ecosystem_snapshots.proofs import (
    EnvelopeAndHydratedPhase,
    ProvenSnapshot,
    prove_envelope_valid,
    upgrade_to_hydrated,
)
from ml_ecosystem_snapshots.serialization import load_json_data
from ml_switcheroo_types import Err, Invalid, Ok


def parse_semantic_plan(plan_path: Path) -> dict[str, list[str]]:
    """Extract target module and function names from `SEMANTIC_PLAN.md`.

    Args:
        plan_path: Path to `SEMANTIC_PLAN.md`.

    Returns:
        Dictionary mapping module names to lists of expected function names.
    """
    if not plan_path.exists():
        return {}

    content = plan_path.read_text(encoding="utf-8")
    modules: dict[str, list[str]] = {}
    current_module: str | None = None

    for line in content.splitlines():
        m_mod = re.search(r"`([a-zA-Z0-9_\.]+)`", line)
        if line.startswith("## ") and m_mod:
            raw_mod = m_mod.group(1)
            prefix = raw_mod.split(".")[0]
            current_module = raw_mod.replace(prefix, "zero_optax", 1)
            modules.setdefault(current_module, [])
            continue
        if line.startswith("## ") and not current_module:
            current_module = "zero_optax"
            modules.setdefault(current_module, [])
            continue

        if current_module is not None:
            m_item = re.match(r"^\s*- \[[xX ]\] `([a-zA-Z0-9_]+)`(?:[: ].*)?", line)
            if m_item:
                funcs_part = m_item.group(1)
                funcs = [f.strip(" `") for f in funcs_part.split("/") if f.strip(" `")]
                modules[current_module].extend(funcs)
    return modules


def parse_todo_plan_unchecked(todo_plan_path: Path) -> set[str]:
    """Extract unchecked `- [ ]` API paths from `TODO_PLAN.md`.

    Args:
        todo_plan_path: Path to `TODO_PLAN.md`.

    Returns:
        Set of canonical `optax.*` API paths that are still unchecked (`- [ ]`).
    """
    if not todo_plan_path.exists():
        return set()

    unchecked: set[str] = set()
    content = todo_plan_path.read_text(encoding="utf-8")
    for line in content.splitlines():
        match = re.search(
            r"^\s*-\s*\[\s\]\s*.*`((?:optax|zero_optax)\.[a-zA-Z0-9_\.]+)`",
            line,
        )
        if match:
            raw_path = match.group(1)
            canonical = (
                "optax." + raw_path[len("zero_optax.") :]
                if raw_path.startswith("zero_optax.")
                else raw_path
            )
            unchecked.add(canonical)
    return unchecked


def _resolve_default_snapshot_path(
    cache_path: Path | None = None,
    snapshot_name: str = "optax_v0.2.9.json",
) -> Path:
    """Resolve the default `optax_v0.2.9.json` path from `ml-ecosystem-snapshots` (`v0.0.11`) or cache.

    Args:
        cache_path: Optional override path for a cached snapshot file.
        snapshot_name: Target snapshot filename to resolve via `resolve_snapshot_path`.

    Returns:
        Resolved `Path` to `optax_v0.2.9.json` (or fallback `Path(snapshot_name)` if absent).
    """
    if cache_path is not None and cache_path.exists():
        return cache_path
    resolved = resolve_snapshot_path(snapshot_name)
    if isinstance(resolved, Ok):
        return Path(resolved.value)
    return Path(snapshot_name)


def _load_target_submodules(
    module_names: tuple[str, ...] = (
        "optax",
        "optax.assignment",
        "optax.losses",
        "optax.perturbations",
        "optax.projections",
        "optax.schedules",
        "optax.second_order",
        "optax.transforms",
        "optax.tree_utils",
    ),
) -> dict[str, ModuleType]:
    """Load `zero_optax` and all available submodules into a lookup dictionary.

    Args:
        module_names: Tuple of canonical `optax.*` module names to attempt importing.

    Returns:
        Mapping from canonical `optax.*` module prefix to the loaded `ModuleType`.
    """
    submodules: dict[str, ModuleType] = {}
    for mod_key in module_names:
        target_mod_name = "zero_optax" + mod_key[len("optax") :]
        try:
            submodules[mod_key] = importlib.import_module(target_mod_name)
        except ImportError:
            continue
    return submodules


def _check_endpoint_params(
    endpoint_path: str,
    actual_params: Sequence[inspect.Parameter],
    expected_specs: Sequence[tuple[str, str]],
    *,
    is_class_endpoint: bool = False,
) -> list[str]:
    """Compare `actual_params` against `expected_specs`, allowing trailing defaulted v0.2.9 parameters.

    Args:
        endpoint_path: Canonical `optax.*` API path for diagnostic formatting.
        actual_params: Inspected `inspect.Parameter` sequence from `zero_optax`.
        expected_specs: Sequence of `(param_name, param_kind)` tuples from the snapshot.
        is_class_endpoint: Whether the target symbol is a class (`*State`, `Lookahead`, `MultiSteps`, etc.).

    Returns:
        List of parameter mismatch error strings (empty when 100% compliant).
    """
    if is_class_endpoint:
        exp_core = [
            (n, k)
            for n, k in expected_specs
            if k not in ("VAR_POSITIONAL", "VAR_KEYWORD")
        ]
        has_var = any(k in ("VAR_POSITIONAL", "VAR_KEYWORD") for _, k in expected_specs)
        if not exp_core and (has_var or not expected_specs):
            return []
        act_core = [
            p
            for p in actual_params
            if p.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]
        if len(act_core) < len(exp_core):
            return [
                f"{endpoint_path}: parameter count mismatch ({len(act_core)} vs {len(exp_core)})"
            ]
        cls_errors: list[str] = []
        for act_p, (exp_name, _exp_kind) in zip(act_core, exp_core):
            if act_p.name != exp_name:
                cls_errors.append(
                    f"{endpoint_path}: parameter name mismatch '{act_p.name}' != '{exp_name}'"
                )
        for extra_p in act_core[len(exp_core) :]:
            if extra_p.default is inspect.Parameter.empty:
                cls_errors.append(
                    f"{endpoint_path}: non-defaulted extra class parameter '{extra_p.name}'"
                )
        return cls_errors

    exp_non_kw = [(n, k) for n, k in expected_specs if k != "KEYWORD_ONLY"]
    exp_kw = [(n, k) for n, k in expected_specs if k == "KEYWORD_ONLY"]
    normalized_expected = (
        [*exp_non_kw, *exp_kw]
        if any(k == "VAR_POSITIONAL" for _, k in exp_non_kw) and exp_kw
        else list(expected_specs)
    )

    exp_names = {n for n, _ in normalized_expected}
    comparable_actual = [
        p
        for p in actual_params
        if not (
            p.name not in exp_names
            and p.default is not inspect.Parameter.empty
            and len(actual_params) > len(normalized_expected)
            and len(normalized_expected) > 0
        )
    ]

    if len(comparable_actual) < len(normalized_expected) or (
        not normalized_expected and len(comparable_actual) > 0
    ):
        return [
            f"{endpoint_path}: parameter count mismatch ({len(actual_params)} vs {len(expected_specs)})"
        ]
    has_required_extra = any(
        extra_p.default is inspect.Parameter.empty
        and extra_p.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for extra_p in comparable_actual[len(normalized_expected) :]
    )
    if has_required_extra:
        return [
            f"{endpoint_path}: parameter count mismatch ({len(actual_params)} vs {len(expected_specs)})"
        ]

    param_errors: list[str] = []
    for act_p, (exp_name, exp_kind) in zip(comparable_actual, normalized_expected):
        same_var_pos = (
            act_p.kind.name == "VAR_POSITIONAL" and exp_kind == "VAR_POSITIONAL"
        )
        if not same_var_pos and act_p.name != exp_name:
            param_errors.append(
                f"{endpoint_path}: parameter name mismatch '{act_p.name}' != '{exp_name}'"
            )
        compatible_kw_only = (
            act_p.kind.name == "KEYWORD_ONLY"
            and exp_kind == "POSITIONAL_OR_KEYWORD"
            and act_p.default is not inspect.Parameter.empty
        )
        if act_p.kind.name != exp_kind and not compatible_kw_only:
            param_errors.append(
                f"{endpoint_path}({act_p.name}): parameter kind mismatch '{act_p.kind.name}' != '{exp_kind}'"
            )
    return param_errors


def _hydrate_proven_snapshot(
    snapshot_path: Path,
) -> ProvenSnapshot[EnvelopeAndHydratedPhase] | None:
    """Attempt to prove and hydrate `snapshot_path` via `ml-ecosystem-snapshots` `v0.0.11`.

    Args:
        snapshot_path: Filesystem path to a candidate JSON snapshot envelope.

    Returns:
        Hydrated `ProvenSnapshot[EnvelopeAndHydratedPhase]` when valid, or `None` for partial synthetic test fixtures.
    """
    loaded_res = load_json_data(str(snapshot_path))
    if (
        isinstance(loaded_res, Err)
        or not isinstance(loaded_res.value, dict)
        or "schema_version" not in loaded_res.value
    ):
        return None
    env_val = prove_envelope_valid(loaded_res.value)
    if isinstance(env_val, Invalid):
        return None
    hyd_val = upgrade_to_hydrated(env_val.value)
    if isinstance(hyd_val, Invalid):
        return None
    return hyd_val.value


def audit_src_against_proven_snapshot(
    proven: ProvenSnapshot[EnvelopeAndHydratedPhase],
    src_root: Path = Path("src/zero_optax"),
) -> list[str]:
    """Audit `src_root/__init__.py` Python AST source against `proven` via `audit_module_sources`.

    Args:
        proven: Hydrated `ProvenSnapshot` for `optax_v0.2.9.json`.
        src_root: Root source directory of `zero_optax`.

    Returns:
        List of AST extraction diagnostic strings (empty when the root module parses cleanly).
    """
    init_py = src_root / "__init__.py"
    if not init_py.is_file():
        return []
    sources: dict[str, str] = {
        init_py.as_posix(): init_py.read_text(encoding="utf-8"),
    }
    report_val = audit_module_sources(sources, proven)
    if isinstance(report_val, Invalid):
        return [f"AST source audit error: {report_val.errors.head}"]
    return []


def verify_canonical_optax_ops() -> list[str]:
    """Verify every canonical symbol in `CANONICAL_OPTAX_OPS` and `catalogs/optax_ops.json` is exported by `zero_optax`.

    Returns:
        List of missing canonical symbol diagnostics (empty if 100% present).
    """
    loaded_mods = _load_target_submodules()
    mod_members = {k: dict(inspect.getmembers(mod)) for k, mod in loaded_mods.items()}
    missing_ops: list[str] = []
    for spec in CANONICAL_OPTAX_OPS:
        if not any(spec.name in members for members in mod_members.values()):
            missing_ops.append(f"Missing CANONICAL_OPTAX_OPS symbol: {spec.name}")
    catalog_res = load_op_schema_catalog("optax")
    if isinstance(catalog_res, Ok):
        for op_name in catalog_res.value:
            if op_name in ("AdamUpdate", "SgdUpdate"):
                continue
            if not any(op_name in members for members in mod_members.values()):
                missing_ops.append(f"Missing optax_ops catalog symbol: {op_name}")
    return missing_ops


def verify_snapshot_v029(
    snapshot_path: Path | None = None,
    todo_plan_path: Path | None = None,
) -> list[str]:
    """Verify `zero_optax` signatures against `ml-ecosystem-snapshots` (`v0.0.11`) `optax_v0.2.9.json`.

    Hydrates full snapshot envelopes into `ProvenSnapshot[EnvelopeAndHydratedPhase]` witnesses
    while preserving fallback validation for minimal synthetic JSON fixtures in unit tests.

    Args:
        snapshot_path: Optional explicit path to `optax_v0.2.9.json`. If None,
            resolves via `ml_ecosystem_snapshots` (`v0.0.11`).
        todo_plan_path: Optional path to `TODO_PLAN.md` for tracking unchecked `- [ ]` API items.

    Returns:
        List of mismatch description strings (empty if all active items are 100% compliant).
    """
    target_snap: Path = (
        snapshot_path if snapshot_path is not None else _resolve_default_snapshot_path()
    )
    if not target_snap.exists():
        return []

    resolved_todo_plan = (
        todo_plan_path
        if todo_plan_path is not None
        else (Path("TODO_PLAN.md") if snapshot_path is None else None)
    )
    unchecked_planned: set[str] = (
        parse_todo_plan_unchecked(resolved_todo_plan)
        if resolved_todo_plan is not None
        else set()
    )

    loaded_mods = _load_target_submodules()
    submodules = {k: dict(inspect.getmembers(mod)) for k, mod in loaded_mods.items()}

    proven = _hydrate_proven_snapshot(target_snap)
    if proven is not None:
        errors: list[str] = []
        for _cat_name, refs in proven.hydrated_categories:
            for ref in refs:
                all_paths = [
                    p
                    for p in [ref.api_path, *(ref.aliases or ())]
                    if p
                    and p not in unchecked_planned
                    and ref.api_path not in unchecked_planned
                ]
                exp_specs = [(p.name, p.kind.value) for p in ref.params]
                for endpoint_path in all_paths:
                    parts = endpoint_path.split(".")
                    parent_path = ".".join(parts[:-1])
                    sym_name = parts[-1]
                    if parent_path not in submodules:
                        errors.append(
                            f"Missing submodule {parent_path} for endpoint: {endpoint_path}"
                        )
                        continue
                    ns = submodules[parent_path]
                    if sym_name not in ns or not callable(ns[sym_name]):
                        errors.append(
                            f"Missing or non-callable endpoint in {parent_path}: {endpoint_path}"
                        )
                        continue
                    target_obj = ns[sym_name]
                    sig = inspect.signature(target_obj)
                    errors.extend(
                        _check_endpoint_params(
                            endpoint_path,
                            list(sig.parameters.values()),
                            exp_specs,
                            is_class_endpoint=inspect.isclass(target_obj),
                        )
                    )
        if snapshot_path is None:
            errors.extend(verify_canonical_optax_ops())
            errors.extend(audit_src_against_proven_snapshot(proven))
        return errors

    loaded = json.loads(target_snap.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return []

    categories = loaded.get("categories")
    if not isinstance(categories, dict):
        return []

    raw_errors: list[str] = []
    for cat_items in categories.values():
        if not isinstance(cat_items, list):
            continue
        for item in cat_items:
            if not isinstance(item, dict):
                continue
            api_path = str(item.get("api_path", ""))
            raw_aliases = item.get("aliases", [])
            aliases: list[str] = (
                [str(a) for a in raw_aliases if isinstance(a, str)]
                if isinstance(raw_aliases, list)
                else []
            )
            all_paths = [
                p
                for p in [api_path, *aliases]
                if p
                and p not in unchecked_planned
                and api_path not in unchecked_planned
            ]
            for endpoint_path in all_paths:
                parts = endpoint_path.split(".")
                parent_path = ".".join(parts[:-1])
                sym_name = parts[-1]
                if parent_path not in submodules:
                    raw_errors.append(
                        f"Missing submodule {parent_path} for endpoint: {endpoint_path}"
                    )
                    continue
                ns = submodules[parent_path]
                if sym_name not in ns or not callable(ns[sym_name]):
                    raw_errors.append(
                        f"Missing or non-callable endpoint in {parent_path}: {endpoint_path}"
                    )
                    continue
                fn = ns[sym_name]
                sig = inspect.signature(fn)
                actual_params = list(sig.parameters.values())
                expected_params = item.get("params", [])
                if not isinstance(expected_params, list):
                    continue
                if len(actual_params) != len(expected_params):
                    raw_errors.append(
                        f"{endpoint_path}: parameter count mismatch ({len(actual_params)} vs {len(expected_params)})"
                    )
                    continue
                for act_p, exp_p in zip(actual_params, expected_params):
                    if not isinstance(exp_p, dict):
                        continue
                    exp_name = str(exp_p.get("name", ""))
                    exp_kind = str(exp_p.get("kind", ""))
                    if act_p.name != exp_name:
                        raw_errors.append(
                            f"{endpoint_path}: parameter name mismatch '{act_p.name}' != '{exp_name}'"
                        )
                    if act_p.kind.name != exp_kind:
                        raw_errors.append(
                            f"{endpoint_path}({act_p.name}): parameter kind mismatch '{act_p.kind.name}' != '{exp_kind}'"
                        )
    return raw_errors


verify_snapshot_v028 = verify_snapshot_v029


def check_compliance(
    plan_path: Path | None = None,
    todo_path: Path | None = None,
    snapshot_path: Path | None = None,
    todo_plan_path: Path | None = None,
) -> int:
    """Validate `SEMANTIC_PLAN.md`, `TODO_PLAN.md`, and `optax_v0.2.9.json` (`v0.0.11`) compliance.

    Args:
        plan_path: Optional path to `SEMANTIC_PLAN.md`.
        todo_path: Optional path to write a compliance report markdown file.
        snapshot_path: Optional path to `optax_v0.2.9.json`.
        todo_plan_path: Optional path to `TODO_PLAN.md`.

    Returns:
        `0` if 100% compliant and optional `todo_path` is up to date, `1` otherwise.
    """
    resolved_plan = Path("SEMANTIC_PLAN.md") if plan_path is None else plan_path

    if not resolved_plan.exists():
        print("SEMANTIC_PLAN.md not found, skipping compliance check.")
        return 0

    modules = parse_semantic_plan(resolved_plan)
    if not modules or all(len(funcs) == 0 for funcs in modules.values()):
        print("No parsable API targets found in SEMANTIC_PLAN.md")
        return 0

    missing: list[str] = []
    total = 0
    implemented = 0

    for mod_name, funcs in modules.items():
        if not funcs:
            continue
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            missing.extend([f"{mod_name}.{f}" for f in funcs])
            total += len(funcs)
            continue

        mod_dict = dict(inspect.getmembers(mod))
        for f_name in funcs:
            total += 1
            if f_name in mod_dict:
                implemented += 1
            else:
                missing.append(f"{mod_name}.{f_name}")

    pct = (implemented / total) * 100.0 if total > 0 else 100.0

    todo_updated = False
    if todo_path is not None:
        current_todo = (
            todo_path.read_text(encoding="utf-8") if todo_path.exists() else ""
        )

        new_todo_lines = [
            "# OPTAX_TODO.md",
            "--- Compliance Report ---",
            f"Overall Compliance: {pct:.1f}%",
            "",
            "Breakdown by Module:",
        ]
        for mod_name, funcs in modules.items():
            if not funcs:
                continue
            orig_mod_name = mod_name.replace("zero_optax", "optax")
            mod_implemented = sum(
                1 for f_name in funcs if f"{mod_name}.{f_name}" not in missing
            )
            mod_pct = (mod_implemented / len(funcs)) * 100.0
            new_todo_lines.append(
                f"  - {orig_mod_name}: {mod_pct:.1f}% ({mod_implemented}/{len(funcs)})"
            )

        if missing:
            new_todo_lines.append("")
            new_todo_lines.append("Missing APIs:")
            for m in missing:
                new_todo_lines.append(f"  - {m}")

        new_todo = chr(10).join(new_todo_lines) + chr(10)
        if new_todo != current_todo:
            todo_path.write_text(new_todo, encoding="utf-8")
            print("Updated OPTAX_TODO.md.")
            todo_updated = True

    snapshot_errors = verify_snapshot_v029(
        snapshot_path=snapshot_path,
        todo_plan_path=todo_plan_path,
    )
    if missing or snapshot_errors:
        print("COMPLIANCE FAILURE:")
        for m in missing:
            print(f"  - Missing: {m}")
        for err in snapshot_errors:
            print(f"  - Snapshot mismatch: {err}")
        print(f"Overall Compliance: {pct:.1f}% ({implemented}/{total})")
        return 1

    print(f"Compliance Check Passed! 100% compliant ({implemented}/{total} APIs).")
    return 1 if todo_updated else 0


if __name__ == "__main__":
    sys.exit(check_compliance())
