"""Validated NewType domain identifiers and total smart constructors for zero-optax."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_ir import (
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    MeshAxisName,
    NodeId,
    NonEmpty,
    Ok,
    OpName,
    Result,
    SsaValueName,
    Valid,
    Validation,
    is_non_bool_int,
)

from zero_optax._algebra.errors import (
    HyperparameterDomainFault,
    IrUpstreamDomainFault,
    ShapeRankDomainFault,
    ZeroOptaxDomainError,
)

CanonicalAxisIndex = NewType("CanonicalAxisIndex", int)
ValidatedShape = NewType("ValidatedShape", tuple[int, ...])
PositiveStepCount = NewType("PositiveStepCount", int)
NonNegativeScalar = NewType("NonNegativeScalar", float)
DecayRate = NewType("DecayRate", float)
HyperparamKey = NewType("HyperparamKey", str)


def validate_axis_index(
    axis: int,
    ndim: int,
    operation: str = "axis",
) -> Result[ZeroOptaxDomainError, CanonicalAxisIndex]:
    """Validate and canonicalize a signed axis index into `[0, ndim)`, rejecting booleans.

    Args:
        axis: Candidate signed integer axis index.
        ndim: Positive tensor rank.
        operation: Operation label for diagnostic messages.

    Returns:
        `Ok(CanonicalAxisIndex)` when in-bounds, or `Err(ShapeRankDomainFault)`.
    """
    if not is_non_bool_int(axis) or not is_non_bool_int(ndim) or ndim <= 0:
        return Err(
            ShapeRankDomainFault(
                actual_shape=(),
                expected_pattern=f"axis in [-{ndim}, {ndim})",
                operation=f"{operation}: axis {axis!r} out of bounds for rank {ndim!r}.",
            )
        )
    normalized = axis if axis >= 0 else ndim + axis
    if normalized < 0 or normalized >= ndim:
        return Err(
            ShapeRankDomainFault(
                actual_shape=(),
                expected_pattern=f"axis in [-{ndim}, {ndim})",
                operation=f"{operation}: axis {axis} out of bounds for rank {ndim}.",
            )
        )
    return Ok(CanonicalAxisIndex(normalized))


def validate_shape_dims(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroOptaxDomainError], ValidatedShape]:
    """Applicatively validate every dimension in `dims`, accumulating all errors into `NonEmpty`.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        operation: Operation label for diagnostic reporting.

    Returns:
        `Valid(ValidatedShape)` when all dimensions are non-boolean non-negative ints, else `Invalid`.
    """
    faults: list[ZeroOptaxDomainError] = []
    cleaned: list[int] = []
    raw_tuple = tuple(int(d) for d in dims)
    for idx, dim in enumerate(dims):
        if not is_non_bool_int(dim):
            faults.append(
                ShapeRankDomainFault(
                    actual_shape=raw_tuple,
                    expected_pattern="tuple[NonNegativeInt, ...]",
                    operation=f"{operation}: dimension[{idx}] must be a non-boolean int, got {dim!r}.",
                )
            )
        elif dim < 0:
            faults.append(
                ShapeRankDomainFault(
                    actual_shape=raw_tuple,
                    expected_pattern="tuple[NonNegativeInt, ...]",
                    operation=f"{operation}: dimension[{idx}] must be >= 0, got {dim}.",
                )
            )
        else:
            cleaned.append(dim)
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(ValidatedShape(tuple(cleaned)))


def validate_positive_steps(
    steps: int,
    *,
    param_name: str = "steps",
    message: str | None = None,
) -> Result[ZeroOptaxDomainError, PositiveStepCount]:
    """Validate a strictly positive step or window count (`>= 1`), rejecting booleans.

    Args:
        steps: Candidate step, synchronization period, or history window count.
        param_name: Parameter name for diagnostic attribution.
        message: Optional exact upstream error message override.

    Returns:
        `Ok(PositiveStepCount)` when `steps >= 1` and non-boolean, else `Err(HyperparameterDomainFault)`.
    """
    if not is_non_bool_int(steps) or steps < 1:
        diag = message if message is not None else f"{param_name} must be >= 1."
        return Err(
            HyperparameterDomainFault(
                param_name=param_name,
                actual_repr=repr(steps),
                constraint=diag,
            )
        )
    return Ok(PositiveStepCount(steps))


def validate_non_negative_scalar(
    value: float | int,
    *,
    param_name: str = "scale",
    message: str | None = None,
) -> Result[ZeroOptaxDomainError, NonNegativeScalar]:
    """Validate a finite non-negative real scalar (`>= 0.0`), rejecting booleans and `NaN`.

    Args:
        value: Candidate scalar threshold, norm clip, or projection scale.
        param_name: Parameter name for diagnostic attribution.
        message: Optional exact upstream error message override.

    Returns:
        `Ok(NonNegativeScalar)` when finite and `>= 0.0`, else `Err(HyperparameterDomainFault)`.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        diag = (
            message
            if message is not None
            else f"{param_name} must be a non-negative real number, got {value!r}."
        )
        return Err(
            HyperparameterDomainFault(
                param_name=param_name,
                actual_repr=repr(value),
                constraint=diag,
            )
        )
    fval = float(value)
    if math.isnan(fval) or fval < 0.0:
        diag = (
            message
            if message is not None
            else f"{param_name} must be >= 0, got {value}."
        )
        return Err(
            HyperparameterDomainFault(
                param_name=param_name,
                actual_repr=repr(value),
                constraint=diag,
            )
        )
    return Ok(NonNegativeScalar(fval))


def validate_decay_rate(
    rate: float | int,
    *,
    param_name: str = "decay",
    allow_one: bool = True,
) -> Result[ZeroOptaxDomainError, DecayRate]:
    """Validate an exponential moving-average or momentum decay factor in `[0.0, 1.0]` (or `[0.0, 1.0)`).

    Args:
        rate: Candidate decay rate scalar.
        param_name: Parameter name for diagnostic attribution.
        allow_one: Whether `1.0` is permitted (`True` for `[0.0, 1.0]`, `False` for `[0.0, 1.0)`).

    Returns:
        `Ok(DecayRate)` when in-range and non-boolean, else `Err(HyperparameterDomainFault)`.
    """
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        return Err(
            HyperparameterDomainFault(
                param_name=param_name,
                actual_repr=repr(rate),
                constraint=f"{param_name} must be a real float in [0, 1], got {rate!r}.",
            )
        )
    frate = float(rate)
    upper_invalid = frate > 1.0 if allow_one else frate >= 1.0
    bracket = "[0.0, 1.0]" if allow_one else "[0.0, 1.0)"
    if math.isnan(frate) or frate < 0.0 or upper_invalid:
        return Err(
            HyperparameterDomainFault(
                param_name=param_name,
                actual_repr=repr(rate),
                constraint=f"{param_name} must lie in {bracket}, got {rate}.",
            )
        )
    return Ok(DecayRate(frate))


def parse_hyperparam_key(raw: str) -> Result[ZeroOptaxDomainError, HyperparamKey]:
    """Validate a non-empty Python identifier key for hyperparameter injection or state lookup.

    Args:
        raw: Candidate hyperparameter identifier string.

    Returns:
        `Ok(HyperparamKey)` when `raw` is a valid Python identifier, else `Err(IrUpstreamDomainFault)`.
    """
    if not raw or not raw.isidentifier():
        return Err(
            IrUpstreamDomainFault(
                IdentifierParseError(
                    kind=IdentifierKind.SSA_VALUE_NAME,
                    raw_value=raw,
                    reason=f"Hyperparameter key must be a valid Python identifier, got {raw!r}.",
                )
            )
        )
    return Ok(HyperparamKey(raw))


__all__ = [
    "CanonicalAxisIndex",
    "DecayRate",
    "HyperparamKey",
    "MeshAxisName",
    "NodeId",
    "NonNegativeScalar",
    "OpName",
    "PositiveStepCount",
    "SsaValueName",
    "ValidatedShape",
    "parse_hyperparam_key",
    "validate_axis_index",
    "validate_decay_rate",
    "validate_non_negative_scalar",
    "validate_positive_steps",
    "validate_shape_dims",
]
