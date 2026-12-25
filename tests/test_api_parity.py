"""API signature parity tests against `ml-ecosystem-snapshots` `v0.0.11` (`optax_v0.2.9.json` and `optax_ops.json`)."""

from __future__ import annotations

import importlib.metadata
import inspect
import re
from pathlib import Path
from types import FunctionType, ModuleType

import optax
import pytest
from ml_ecosystem_snapshots import load_op_schema_catalog
from ml_switcheroo_types import Ok

import zero_optax
from scripts.check_api_compliance import compute_snapshot_compliance
from scripts.check_compliance import verify_snapshot_v029
from scripts.generate_api_snapshot import generate_snapshot
from zero_optax import combine


def get_exported_functions(module: ModuleType) -> dict[str, FunctionType]:
    """Collect all public functions listed in `module.__all__`.

    Args:
        module: Target Python module (`zero_optax`).

    Returns:
        Dictionary mapping exported symbol names to their function objects.
    """
    funcs: dict[str, FunctionType] = {}
    mod_vars = dict(inspect.getmembers(module))
    raw_all = mod_vars.get("__all__", [])
    names = [str(n) for n in raw_all] if isinstance(raw_all, list) else []
    for name in names:
        if name in mod_vars:
            obj = mod_vars[name]
            if isinstance(obj, FunctionType):
                funcs[name] = obj
    return funcs


def _compare_module_against_snapshot(
    module: ModuleType,
    section_snap: dict[str, list[dict[str, str | int | float | bool | None]]],
) -> list[str]:
    """Compare all exported functions in `module` against in-memory `section_snap`.

    Args:
        module: Module whose exported functions are inspected.
        section_snap: In-memory snapshot dictionary mapping function names to parameter lists.

    Returns:
        List of mismatch descriptions.
    """
    z_funcs = get_exported_functions(module)
    mismatches: list[str] = []

    for fname, z_obj in z_funcs.items():
        if fname not in section_snap or inspect.isclass(z_obj):
            continue

        optax_params = section_snap[fname]
        z_sig = inspect.signature(z_obj)

        z_params_list: list[dict[str, str | int | float | bool | None]] = []
        for pname, p in z_sig.parameters.items():
            has_default = p.default is not inspect.Parameter.empty
            default_val: str | int | float | bool | None = None
            if has_default:
                if isinstance(p.default, (int, float, str, bool)) or p.default is None:
                    default_val = p.default
                else:
                    default_val = "<non-primitive>"
            z_params_list.append(
                {
                    "name": pname,
                    "kind": str(p.kind),
                    "has_default": has_default,
                    "default": default_val,
                }
            )

        if len(z_params_list) != len(optax_params):
            mismatches.append(
                f"{fname}: len mismatch ({len(z_params_list)} vs {len(optax_params)})"
            )
            continue

        for zp, op in zip(z_params_list, optax_params):
            if zp["name"] != op["name"]:
                mismatches.append(
                    f"{fname}: param name mismatch {zp['name']} != {op['name']}"
                )
                continue
            if zp["has_default"] != op["has_default"]:
                mismatches.append(f"{fname}: default mismatch for {zp['name']}")
                continue
            if (
                zp["has_default"]
                and zp["default"] != "<non-primitive>"
                and op["default"] != "<non-primitive>"
                and zp["default"] != op["default"]
            ):
                mismatches.append(
                    f"{fname}: default val mismatch for {zp['name']} ({zp['default']} != {op['default']})"
                )
    return mismatches


def test_api_parity_v029_snapshot() -> None:
    """Assert 100% signature parity against `ml-ecosystem-snapshots` `v0.0.11` (`optax_v0.2.9.json` & `optax_ops.json`)."""
    errors = verify_snapshot_v029()
    assert errors == [], "Snapshot v0.2.9 mismatches: " + "; ".join(errors)

    catalog_res = load_op_schema_catalog("optax")
    assert isinstance(catalog_res, Ok)
    assert len(catalog_res.value) >= 7

    snap_total, snap_impl, snap_pct, snap_missing = compute_snapshot_compliance()
    assert snap_missing == set()
    assert snap_total == snap_impl
    assert snap_pct == 100.0


def test_api_parity_in_memory_snapshot_and_state_classes() -> None:
    """Assert in-memory API signatures and all exported `*State` / `ApplyEvery` classes define `_fields`, `_asdict`, `_make`."""
    assert not (Path(__file__).parent / "optax_api_snapshot.json").exists()
    in_memory_snapshot = generate_snapshot(zero_optax)
    submodules: dict[str, ModuleType] = {
        "root": zero_optax,
        "losses": zero_optax.losses,
        "schedules": zero_optax.schedules,
        "optimizers": zero_optax.optimizers,
        "combine": combine,
    }
    mismatches: list[str] = []
    for section_name, mod in submodules.items():
        if section_name in in_memory_snapshot:
            mismatches.extend(
                _compare_module_against_snapshot(mod, in_memory_snapshot[section_name])
            )

    root_vars = dict(inspect.getmembers(zero_optax))
    expected_states = {
        name
        for name in zero_optax.__all__
        if (name.endswith("State") and name != "OptState") or name == "ApplyEvery"
    }
    verified_states: set[str] = set()
    for name in sorted(expected_states):
        assert name in root_vars, f"Missing exported state class {name}"
        cls_obj = root_vars[name]
        assert inspect.isclass(cls_obj), f"{name} should be a class"
        cls_members = dict(inspect.getmembers(cls_obj))
        assert "_fields" in cls_members, f"{name} must define _fields"
        assert "_asdict" in cls_members, f"{name} must define _asdict"
        assert "_make" in cls_members, f"{name} must define _make"
        verified_states.add(name)
    assert verified_states == expected_states
    assert len(verified_states) == 62

    if mismatches:
        pytest.fail("API Parity Mismatches found: " + "; ".join(mismatches))


def test_version_and_packaging_configuration() -> None:
    """Verify `__version__`, dynamic `pyproject.toml` metadata, requirements files, and singular `ci.yml`."""
    repo_root = Path(__file__).resolve().parent.parent
    assert zero_optax.__version__ == "0.2.9"
    assert zero_optax.__version__ == optax.__version__
    assert importlib.metadata.version("zero_optax") == zero_optax.__version__

    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert not re.search(r"^\s*version\s*=", pyproject_text, flags=re.MULTILINE)
    assert "[project.optional-dependencies]" not in pyproject_text
    assert 'dynamic = ["version", "dependencies", "optional-dependencies"]' in (
        pyproject_text
    )
    assert "[tool.hatch.version]" in pyproject_text
    assert 'path = "src/zero_optax/__init__.py"' in pyproject_text
    assert "[tool.hatch.metadata.hooks.requirements_txt]" in pyproject_text
    assert (
        "[tool.hatch.metadata.hooks.requirements_txt.optional-dependencies]"
        in pyproject_text
    )

    seen_req_packages: dict[str, str] = {}
    for req_name in (
        "requirements.txt",
        "requirements-dev.txt",
        "requirements-test.txt",
        "requirements-reference.txt",
    ):
        req_path = repo_root / req_name
        assert req_path.is_file(), f"Missing {req_name}"
        req_content = req_path.read_text(encoding="utf-8")
        assert req_content.strip() != ""
        assert "git+https://github.com/SamuelMarks/zero" not in req_content
        for raw_line in req_content.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith(("#", "-r ")):
                continue
            pkg_key = (
                re.split(r"[\s@>=<!~;\[]", stripped, maxsplit=1)[0]
                .strip()
                .lower()
                .replace("_", "-")
            )
            assert pkg_key not in seen_req_packages, (
                f"Duplicate dependency '{pkg_key}' in {req_name} and "
                f"{seen_req_packages[pkg_key]}"
            )
            seen_req_packages[pkg_key] = req_name

    req_test_text = (repo_root / "requirements-test.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in req_test_text
    assert "-r requirements-reference.txt" in req_test_text
    req_dev_text = (repo_root / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "-r requirements-test.txt" in req_dev_text

    runtime_reqs = [
        line.strip()
        for line in (repo_root / "requirements.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    expected_types = (
        "ml-switcheroo-types @ https://github.com/SamuelMarks/ml-switcheroo-types/"
        "releases/download/v0.0.2/ml_switcheroo_types-0.0.2-py3-none-any.whl"
    )
    expected_ir = (
        "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/"
        "releases/download/v0.0.12/ml_switcheroo_ir-0.0.12-py3-none-any.whl"
    )
    expected_compiler = (
        "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/"
        "releases/download/v0.0.7/ml_switcheroo_compiler-0.0.7-py3-none-any.whl"
    )
    expected_zero_jax = (
        "zero-jax @ https://github.com/SamuelMarks/zero-jax/"
        "releases/download/v0.12.2/zero_jax-0.12.2-py3-none-any.whl"
    )
    expected_zero_chex = (
        "zero-chex @ https://github.com/SamuelMarks/zero-chex/"
        "releases/download/v0.1.92/zero_chex-0.1.92-py3-none-any.whl"
    )
    assert expected_types in runtime_reqs
    assert expected_ir in runtime_reqs
    assert expected_compiler in runtime_reqs
    assert expected_zero_jax in runtime_reqs
    assert expected_zero_chex in runtime_reqs
    zero_req_names = {
        line.split("@", 1)[0].strip()
        for line in runtime_reqs
        if line.strip().startswith("zero-")
    }
    assert zero_req_names == {"zero-jax", "zero-chex"}

    installed_requires = importlib.metadata.requires("zero_optax") or []
    assert expected_types in installed_requires
    assert expected_ir in installed_requires
    assert expected_compiler in installed_requires
    assert expected_zero_jax in installed_requires
    assert expected_zero_chex in installed_requires
    extra_scoped_requires = [req for req in installed_requires if "extra ==" in req]
    for extra_req in extra_scoped_requires:
        assert "ml-switcheroo-types" not in extra_req
        assert "ml-switcheroo-ir" not in extra_req
        assert "ml-switcheroo-compiler" not in extra_req

    zero_chex_requires = importlib.metadata.requires("zero_chex") or []
    assert expected_zero_jax in zero_chex_requires

    setup_dev_text = (repo_root / "setup_dev_env.sh").read_text(encoding="utf-8")
    assert "requirements.txt" in setup_dev_text
    assert "requirements-reference.txt" in setup_dev_text
    assert "requirements-test.txt" in setup_dev_text
    assert "requirements-dev.txt" in setup_dev_text
    assert expected_types not in setup_dev_text
    assert expected_ir not in setup_dev_text
    assert expected_compiler not in setup_dev_text
    assert expected_zero_jax not in setup_dev_text
    assert expected_zero_chex not in setup_dev_text
    assert "../zero-jax" not in setup_dev_text
    assert "../zero-chex" not in setup_dev_text

    workflows_dir = repo_root / ".github" / "workflows"
    workflow_files = sorted(
        p.name for p in workflows_dir.iterdir() if p.suffix in (".yml", ".yaml")
    )
    assert workflow_files == ["ci.yml"]
    ci_text = (workflows_dir / "ci.yml").read_text(encoding="utf-8")
    assert "'v*'" in ci_text or '"v*"' in ci_text
    assert "startsWith(github.ref, 'refs/tags/v')" in ci_text
    assert "-py3-none-any.whl" in ci_text
    assert "gh release" in ci_text
    assert expected_types in ci_text
    assert expected_ir in ci_text
    assert expected_compiler in ci_text
    assert expected_zero_jax in ci_text
    assert expected_zero_chex in ci_text
    assert "repository: SamuelMarks/zero-" not in ci_text
    assert "../zero-jax" not in ci_text
    assert "../zero-chex" not in ci_text
