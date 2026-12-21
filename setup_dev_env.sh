#!/bin/bash
set -e
export UV_DYNAMIC_VERSIONING_BYPASS="0.2.9"
export PDM_BUILD_SCM_VERSION="0.2.9"
echo "Setting up local editable environment..."
pip install "ml-switcheroo-types @ https://github.com/SamuelMarks/ml-switcheroo-types/releases/download/v0.0.2/ml_switcheroo_types-0.0.2-py3-none-any.whl" || pip install -e ../ml-switcheroo-types
pip install "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.12/ml_switcheroo_ir-0.0.12-py3-none-any.whl" || pip install -e ../ml-switcheroo-ir
pip install "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.7/ml_switcheroo_compiler-0.0.7-py3-none-any.whl" || pip install -e ../ml-switcheroo-compiler
if [ -d "../griffe/packages/griffelib" ]; then
  pip install --ignore-requires-python --no-deps -e ../griffe/packages/griffelib -e ../griffe/packages/griffecli -e ../griffe
fi
pip install "cdd @ git+https://github.com/offscale/cdd-python.git@master" || pip install -e ../cdd-python
pip install "pydantic>=2.0" "build>=1.0.0" "hatchling>=1.0.0" "hatch-requirements-txt>=0.4.0"
pip install --no-deps "ml-ecosystem-snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.11/ml_ecosystem_snapshots-0.0.11-py3-none-any.whl" || pip install --no-deps -e ../ml-ecosystem-snapshots
pip install --no-deps "zero-jax @ https://github.com/SamuelMarks/zero-jax/releases/download/v0.12.1/zero_jax-0.12.1-py3-none-any.whl" || pip install --no-deps -e ../zero-jax
pip install --no-deps "zero-chex @ https://github.com/SamuelMarks/zero-chex/releases/download/v0.1.92/zero_chex-0.1.92-py3-none-any.whl" || pip install --no-deps -e ../zero-chex
pip install --no-deps -e .
echo "Done!"
