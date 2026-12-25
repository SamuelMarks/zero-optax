#!/bin/bash
set -euo pipefail
export UV_DYNAMIC_VERSIONING_BYPASS="0.2.9"
export PDM_BUILD_SCM_VERSION="0.2.9"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
  PY_BIN="${VIRTUAL_ENV}/bin/python"
elif [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  PY_BIN="${REPO_ROOT}/.venv/bin/python"
else
  PY_BIN="$(command -v python3 || command -v python)"
fi

USE_UV_PIP=0
if ! "$PY_BIN" -m pip --version >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    USE_UV_PIP=1
  else
    "$PY_BIN" -m ensurepip --upgrade
  fi
fi

pip_install() {
  if [ "$USE_UV_PIP" -eq 1 ]; then
    uv pip install --python "$PY_BIN" "$@"
  else
    "$PY_BIN" -m pip install "$@"
  fi
}

echo "Setting up local editable environment..."
if [ "$USE_UV_PIP" -eq 0 ]; then
  "$PY_BIN" -m pip install --upgrade pip
fi

pip_install colorama "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl"
if [ -d "../griffe/packages/griffelib" ]; then
  if [ "$USE_UV_PIP" -eq 1 ]; then
    uv pip install --python "$PY_BIN" --no-deps -e ../griffe/packages/griffelib -e ../griffe/packages/griffecli -e ../griffe
  else
    "$PY_BIN" -m pip install --ignore-requires-python --no-deps -e ../griffe/packages/griffelib -e ../griffe/packages/griffecli -e ../griffe
  fi
else
  GRIFFE_URLS=(
    "griffelib @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffelib"
    "griffecli @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffecli"
    "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest"
  )
  if [ "$USE_UV_PIP" -eq 1 ]; then
    uv pip install --python "$PY_BIN" --no-deps "${GRIFFE_URLS[@]}"
  else
    "$PY_BIN" -m pip install --ignore-requires-python --no-deps "${GRIFFE_URLS[@]}"
  fi
fi

TMP_MAIN_REQS="$(mktemp)"
TMP_NODEPS_REQS="$(mktemp)"
trap 'rm -f "$TMP_MAIN_REQS" "$TMP_NODEPS_REQS"' EXIT

grep -vhE '^(#|-r |ml-ecosystem-snapshots|zero-|$)' \
  requirements.txt requirements-reference.txt requirements-test.txt requirements-dev.txt > "$TMP_MAIN_REQS"
pip_install -r "$TMP_MAIN_REQS"

grep -hE '^(ml-ecosystem-snapshots|zero-)' \
  requirements.txt requirements-test.txt > "$TMP_NODEPS_REQS"
if [ "$USE_UV_PIP" -eq 1 ]; then
  uv pip install --python "$PY_BIN" --reinstall --no-deps -r "$TMP_NODEPS_REQS"
else
  "$PY_BIN" -m pip install --force-reinstall --no-deps -r "$TMP_NODEPS_REQS"
fi

pip_install --no-build-isolation --no-deps -e .
echo "Done!"
