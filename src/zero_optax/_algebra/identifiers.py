"""Tier-0 refined domain identifiers and total smart constructors re-exported from `ml_switcheroo_types`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_types import (
    CANONICAL_AXIS_INDEX_EQ,
    CANONICAL_AXIS_INDEX_HASH,
    CANONICAL_AXIS_INDEX_ORD,
    NON_NEGATIVE_FLOAT_EQ,
    NON_NEGATIVE_FLOAT_HASH,
    NON_NEGATIVE_FLOAT_ORD,
    NON_NEGATIVE_INT_EQ,
    NON_NEGATIVE_INT_HASH,
    NON_NEGATIVE_INT_ORD,
    POSITIVE_INT_EQ,
    POSITIVE_INT_HASH,
    POSITIVE_INT_ORD,
    SEED_U32_EQ,
    SEED_U32_HASH,
    SEED_U32_ORD,
    UNIT_INTERVAL_FLOAT_EQ,
    UNIT_INTERVAL_FLOAT_HASH,
    UNIT_INTERVAL_FLOAT_ORD,
    VALIDATED_SHAPE_EQ,
    VALIDATED_SHAPE_HASH,
    VALIDATED_SHAPE_MONOID,
    VALIDATED_SHAPE_ORD,
    CanonicalAxisIndex,
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    MeshAxisName,
    NodeId,
    NonEmpty,
    NonNegativeFloat,
    NonNegativeInt,
    Ok,
    OpName,
    PositiveInt,
    Result,
    SeedU32,
    SsaValueName,
    UnitIntervalFloat,
    Valid,
    ValidatedShape,
    Validation,
    is_non_bool_int,
    parse_canonical_axis,
    parse_non_negative_float,
    parse_non_negative_int,
    parse_positive_int,
    parse_seed_u32,
    parse_unit_interval_float,
    validate_concrete_shape,
)

from zero_optax._algebra.errors import (
    HyperparameterDomainFault,
    IrUpstreamDomainFault,
    ShapeRankDomainFault,
    ZeroOptaxDomainError,
)

PositiveStepCount = PositiveInt
NonNegativeScalar = NonNegativeFloat
DecayRate = UnitIntervalFloat
HyperparamKey = NewType("HyperparamKey", str)


def validate_axis_index(
    axis: int,
    ndim: int,
    operation: str = "axis",
) -> Result[ZeroOptaxDomainError, CanonicalAxisIndex]:
    """Validate and canonicalize a signed axis index into `[0, ndim)`, delegating to `parse_canonical_axis`.

    Args:
        axis: Candidate signed integer axis index.
        ndim: Positive tensor rank.
        operation: Operation label for diagnostic messages.

    Returns:
        `Ok(CanonicalAxisIndex)` when in-bounds, or `Err(ShapeRankDomainFault)`.
    """
    parsed = parse_canonical_axis(axis, ndim)
    if isinstance(parsed, Err):
        return Err(
            ShapeRankDomainFault(
                actual_shape=(),
                expected_pattern=f"axis in [-{ndim}, {ndim})",
                operation=f"{operation}: {parsed.error.reason}",
            )
        )
    return Ok(parsed.value)


def validate_shape_dims(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroOptaxDomainError], ValidatedShape]:
    """Applicatively validate every dimension in `dims` via `validate_concrete_shape`.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        operation: Operation label for diagnostic reporting.

    Returns:
        `Valid(ValidatedShape)` when all dimensions are non-boolean non-negative ints, else `Invalid`.
    """
    validated = validate_concrete_shape(dims)
    if isinstance(validated, Valid):
        return Valid(validated.value)
    raw_tuple = tuple(int(d) for d in dims)
    mapped_head: ZeroOptaxDomainError = ShapeRankDomainFault(
        actual_shape=raw_tuple,
        expected_pattern="tuple[NonNegativeInt, ...]",
        operation=f"{operation}: {validated.errors.head.reason}",
    )
    mapped_tail: tuple[ZeroOptaxDomainError, ...] = tuple(
        ShapeRankDomainFault(
            actual_shape=raw_tuple,
            expected_pattern="tuple[NonNegativeInt, ...]",
            operation=f"{operation}: {err.reason}",
        )
        for err in validated.errors.tail
    )
    return Invalid(NonEmpty(head=mapped_head, tail=mapped_tail))


def validate_positive_steps(
    steps: int,
    *,
    param_name: str = "steps",
    message: str | None = None,
) -> Result[ZeroOptaxDomainError, PositiveStepCount]:
    """Validate a strictly positive step or window count (`>= 1`) via `parse_positive_int`.

    Args:
        steps: Candidate step, synchronization period, or history window count.
        param_name: Parameter name for diagnostic attribution.
        message: Optional exact upstream error message override.

    Returns:
        `Ok(PositiveStepCount)` when `steps >= 1` and non-boolean, else `Err(HyperparameterDomainFault)`.
    """
    parsed = parse_positive_int(steps)
    if isinstance(parsed, Err):
        diag = message if message is not None else f"{param_name} must be >= 1."
        return Err(
            HyperparameterDomainFault(
                param_name=param_name,
                actual_repr=repr(steps),
                constraint=diag,
            )
        )
    return Ok(parsed.value)


def validate_non_negative_scalar(
    value: float | int,
    *,
    param_name: str = "scale",
    message: str | None = None,
) -> Result[ZeroOptaxDomainError, NonNegativeScalar]:
    """Validate a finite non-negative real scalar (`>= 0.0`) via `parse_non_negative_float`.

    Args:
        value: Candidate scalar threshold, norm clip, or projection scale.
        param_name: Parameter name for diagnostic attribution.
        message: Optional exact upstream error message override.

    Returns:
        `Ok(NonNegativeScalar)` when finite and `>= 0.0`, else `Err(HyperparameterDomainFault)`.
    """
    parsed = parse_non_negative_float(value)
    if isinstance(parsed, Err):
        diag = (
            message if message is not None else f"{param_name}: {parsed.error.reason}"
        )
        return Err(
            HyperparameterDomainFault(
                param_name=param_name,
                actual_repr=repr(value),
                constraint=diag,
            )
        )
    return Ok(parsed.value)


def validate_decay_rate(
    rate: float | int,
    *,
    param_name: str = "decay",
    allow_one: bool = True,
) -> Result[ZeroOptaxDomainError, DecayRate]:
    """Validate a decay rate in `[0.0, 1.0]` (or `[0.0, 1.0)`) via `parse_unit_interval_float`.

    Args:
        rate: Candidate decay rate scalar.
        param_name: Parameter name for diagnostic attribution.
        allow_one: Whether `1.0` is permitted (`True` for `[0.0, 1.0]`, `False` for `[0.0, 1.0)`).

    Returns:
        `Ok(DecayRate)` when in-range and non-boolean, else `Err(HyperparameterDomainFault)`.
    """
    parsed = parse_unit_interval_float(rate, allow_zero=True, allow_one=allow_one)
    if isinstance(parsed, Err):
        return Err(
            HyperparameterDomainFault(
                param_name=param_name,
                actual_repr=repr(rate),
                constraint=f"{param_name}: {parsed.error.reason}",
            )
        )
    return Ok(parsed.value)


def validate_seed_u32(
    seed: int,
    *,
    param_name: str = "seed",
) -> Result[ZeroOptaxDomainError, SeedU32]:
    """Validate an unsigned 32-bit PRNG seed integer in `[0, 2^32 - 1]` via `parse_seed_u32`.

    Args:
        seed: Candidate integer PRNG seed.
        param_name: Parameter name for diagnostic attribution.

    Returns:
        `Ok(SeedU32)` when valid, else `Err(HyperparameterDomainFault)`.
    """
    parsed = parse_seed_u32(seed)
    if isinstance(parsed, Err):
        return Err(
            HyperparameterDomainFault(
                param_name=param_name,
                actual_repr=repr(seed),
                constraint=f"{param_name}: {parsed.error.reason}",
            )
        )
    return Ok(parsed.value)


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
    "CANONICAL_AXIS_INDEX_EQ",
    "CANONICAL_AXIS_INDEX_HASH",
    "CANONICAL_AXIS_INDEX_ORD",
    "NON_NEGATIVE_FLOAT_EQ",
    "NON_NEGATIVE_FLOAT_HASH",
    "NON_NEGATIVE_FLOAT_ORD",
    "NON_NEGATIVE_INT_EQ",
    "NON_NEGATIVE_INT_HASH",
    "NON_NEGATIVE_INT_ORD",
    "POSITIVE_INT_EQ",
    "POSITIVE_INT_HASH",
    "POSITIVE_INT_ORD",
    "SEED_U32_EQ",
    "SEED_U32_HASH",
    "SEED_U32_ORD",
    "UNIT_INTERVAL_FLOAT_EQ",
    "UNIT_INTERVAL_FLOAT_HASH",
    "UNIT_INTERVAL_FLOAT_ORD",
    "VALIDATED_SHAPE_EQ",
    "VALIDATED_SHAPE_HASH",
    "VALIDATED_SHAPE_MONOID",
    "VALIDATED_SHAPE_ORD",
    "CanonicalAxisIndex",
    "DecayRate",
    "HyperparamKey",
    "MeshAxisName",
    "NodeId",
    "NonNegativeFloat",
    "NonNegativeInt",
    "NonNegativeScalar",
    "OpName",
    "PositiveInt",
    "PositiveStepCount",
    "SeedU32",
    "SsaValueName",
    "UnitIntervalFloat",
    "ValidatedShape",
    "is_non_bool_int",
    "parse_canonical_axis",
    "parse_hyperparam_key",
    "parse_non_negative_float",
    "parse_non_negative_int",
    "parse_positive_int",
    "parse_seed_u32",
    "parse_unit_interval_float",
    "validate_axis_index",
    "validate_concrete_shape",
    "validate_decay_rate",
    "validate_non_negative_scalar",
    "validate_positive_steps",
    "validate_seed_u32",
    "validate_shape_dims",
]
