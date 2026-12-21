"""Closed algebraic ZeroOptaxDomainError sum type, catamorphisms, and Optax boundary projection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NoReturn, TypeAlias, TypeVar, Union

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_types import (
    Eq,
    Err,
    Invalid,
    IrDomainError,
    NonEmpty,
    Pretty,
    Result,
    Validation,
    format_ir_domain_error,
)

_R = TypeVar("_R")
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class IrUpstreamDomainFault:
    """Upstream `ml-switcheroo-ir` domain failure embedded into `ZeroOptaxDomainError`.

    Attributes:
        error: Closed `IrDomainError` variant from `ml-switcheroo-ir`.
    """

    error: IrDomainError


@dataclass(frozen=True, slots=True)
class CompilerUpstreamDomainFault:
    """Upstream `ml-switcheroo-compiler` domain failure embedded into `ZeroOptaxDomainError`.

    Attributes:
        error: Closed `CompilerDomainError` variant from `ml-switcheroo-compiler`.
    """

    error: CompilerDomainError


@dataclass(frozen=True, slots=True)
class OptStateTypeDomainFault:
    """Optimizer state container type mismatch variant of `ZeroOptaxDomainError`.

    Attributes:
        expected_state: Expected `OptState` class name.
        actual_type: Formatted representation of the unexpected state's type.
        transform_name: Name of the gradient transformation rejecting `state`.
    """

    expected_state: str
    actual_type: str
    transform_name: str


@dataclass(frozen=True, slots=True)
class MissingParamsDomainFault:
    """Missing required `params` argument in a parameter-dependent `.update(...)` call.

    Attributes:
        transform_name: Name of the gradient transformation requiring `params`.
        detail: Exact diagnostic message matching upstream `optax` (`ValueError`).
    """

    transform_name: str
    detail: str


@dataclass(frozen=True, slots=True)
class HyperparameterDomainFault:
    """Invalid hyperparameter, schedule, clipping, norm, or projection argument variant.

    Attributes:
        param_name: Parameter identifier violating a domain constraint.
        actual_repr: Formatted representation of the offending value.
        constraint: Human-readable diagnostic message matching upstream `optax`.
    """

    param_name: str
    actual_repr: str
    constraint: str


@dataclass(frozen=True, slots=True)
class PyTreeStructureDomainFault:
    """PyTree container hierarchy, arity, or state-dict deserialization mismatch variant.

    Attributes:
        context: Operation name where structural equivalence failed.
        detail: Human-readable structural failure diagnostic.
        is_type_error: Whether boundary projection raises `TypeError` instead of `ValueError`.
    """

    context: str
    detail: str
    is_type_error: bool = False


@dataclass(frozen=True, slots=True)
class StateLookupKeyDomainFault:
    """Missing or ambiguous hyperparameter key lookup failure in `tree_get` / `tree_set`.

    Attributes:
        key: Requested hyperparameter or state field name.
        reason: Exact diagnostic message for `KeyError` projection.
    """

    key: str
    reason: str


@dataclass(frozen=True, slots=True)
class ShapeRankDomainFault:
    """Tensor shape, rank, axis, or broadcast mismatch variant of `ZeroOptaxDomainError`.

    Attributes:
        actual_shape: Observed tensor shape tuple.
        expected_pattern: Expected shape or rank pattern description.
        operation: Human-readable diagnostic message.
    """

    actual_shape: tuple[int, ...]
    expected_pattern: str
    operation: str


@dataclass(frozen=True, slots=True)
class ArrayCoercionDomainFault:
    """Unsupported `ArrayLike`, callable, or schedule coercion input variant.

    Attributes:
        actual_type: Observed runtime type representation.
        detail: Human-readable type diagnostic for `TypeError` projection.
    """

    actual_type: str
    detail: str


@dataclass(frozen=True, slots=True)
class LinesearchDomainFault:
    """Linesearch objective signature or extra-args contract violation variant.

    Attributes:
        detail: Human-readable linesearch diagnostic message.
        is_type_error: Whether boundary projection raises `TypeError` instead of `ValueError`.
    """

    detail: str
    is_type_error: bool = False


@dataclass(frozen=True, slots=True)
class BatchZeroOptaxFault:
    """Non-empty batch of accumulated `ZeroOptaxDomainError` values from applicative `Validation`.

    Attributes:
        errors: Non-empty collection of domain errors.
    """

    errors: NonEmpty[ZeroOptaxDomainError]


ZeroOptaxDomainError: TypeAlias = Union[
    IrUpstreamDomainFault,
    CompilerUpstreamDomainFault,
    OptStateTypeDomainFault,
    MissingParamsDomainFault,
    HyperparameterDomainFault,
    PyTreeStructureDomainFault,
    StateLookupKeyDomainFault,
    ShapeRankDomainFault,
    ArrayCoercionDomainFault,
    LinesearchDomainFault,
    BatchZeroOptaxFault,
]


def fold_zero_optax_error(
    err: ZeroOptaxDomainError,
    *,
    on_ir: Callable[[IrUpstreamDomainFault], _R],
    on_compiler: Callable[[CompilerUpstreamDomainFault], _R],
    on_opt_state_type: Callable[[OptStateTypeDomainFault], _R],
    on_missing_params: Callable[[MissingParamsDomainFault], _R],
    on_hyperparameter: Callable[[HyperparameterDomainFault], _R],
    on_pytree_structure: Callable[[PyTreeStructureDomainFault], _R],
    on_state_lookup_key: Callable[[StateLookupKeyDomainFault], _R],
    on_shape_rank: Callable[[ShapeRankDomainFault], _R],
    on_array_coercion: Callable[[ArrayCoercionDomainFault], _R],
    on_linesearch: Callable[[LinesearchDomainFault], _R],
    on_batch: Callable[[BatchZeroOptaxFault], _R],
) -> _R:
    """Exhaustively fold (catamorphism) a `ZeroOptaxDomainError` sum value into `_R`.

    Args:
        err: Closed `ZeroOptaxDomainError` variant to eliminate.
        on_ir: Eliminator for `IrUpstreamDomainFault`.
        on_compiler: Eliminator for `CompilerUpstreamDomainFault`.
        on_opt_state_type: Eliminator for `OptStateTypeDomainFault`.
        on_missing_params: Eliminator for `MissingParamsDomainFault`.
        on_hyperparameter: Eliminator for `HyperparameterDomainFault`.
        on_pytree_structure: Eliminator for `PyTreeStructureDomainFault`.
        on_state_lookup_key: Eliminator for `StateLookupKeyDomainFault`.
        on_shape_rank: Eliminator for `ShapeRankDomainFault`.
        on_array_coercion: Eliminator for `ArrayCoercionDomainFault`.
        on_linesearch: Eliminator for `LinesearchDomainFault`.
        on_batch: Eliminator for `BatchZeroOptaxFault`.

    Returns:
        Result of applying the matching variant eliminator.
    """
    if isinstance(err, IrUpstreamDomainFault):
        return on_ir(err)
    if isinstance(err, CompilerUpstreamDomainFault):
        return on_compiler(err)
    if isinstance(err, OptStateTypeDomainFault):
        return on_opt_state_type(err)
    if isinstance(err, MissingParamsDomainFault):
        return on_missing_params(err)
    if isinstance(err, HyperparameterDomainFault):
        return on_hyperparameter(err)
    if isinstance(err, PyTreeStructureDomainFault):
        return on_pytree_structure(err)
    if isinstance(err, StateLookupKeyDomainFault):
        return on_state_lookup_key(err)
    if isinstance(err, ShapeRankDomainFault):
        return on_shape_rank(err)
    if isinstance(err, ArrayCoercionDomainFault):
        return on_array_coercion(err)
    if isinstance(err, LinesearchDomainFault):
        return on_linesearch(err)
    return on_batch(err)


def format_zero_optax_error(err: ZeroOptaxDomainError) -> str:
    """Render a `ZeroOptaxDomainError` deterministically into a human-readable diagnostic string.

    Args:
        err: Domain error value to format.

    Returns:
        Formatted diagnostic message string.
    """
    return fold_zero_optax_error(
        err,
        on_ir=lambda f: format_ir_domain_error(f.error),
        on_compiler=lambda f: format_compiler_domain_error(f.error),
        on_opt_state_type=lambda f: (
            f"Expected {f.expected_state} in {f.transform_name}, got {f.actual_type}."
        ),
        on_missing_params=lambda f: f.detail,
        on_hyperparameter=lambda f: f.constraint,
        on_pytree_structure=lambda f: f.detail,
        on_state_lookup_key=lambda f: f.reason,
        on_shape_rank=lambda f: f.operation,
        on_array_coercion=lambda f: f.detail,
        on_linesearch=lambda f: f.detail,
        on_batch=lambda f: "; ".join(
            format_zero_optax_error(item) for item in f.errors
        ),
    )


ZERO_OPTAX_ERROR_EQ: Eq[ZeroOptaxDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_OPTAX_ERROR_PRETTY: Pretty[ZeroOptaxDomainError] = Pretty(
    render=format_zero_optax_error
)


def to_optax_exception(err: ZeroOptaxDomainError) -> Exception:
    """Project a pure `ZeroOptaxDomainError` onto its upstream-compatible Python exception class.

    Args:
        err: Pure algebraic domain error value.

    Returns:
        Concrete `TypeError`, `KeyError`, or `ValueError` instance matching upstream `optax`.
    """
    msg = format_zero_optax_error(err)
    return fold_zero_optax_error(
        err,
        on_ir=lambda _f: ValueError(msg),
        on_compiler=lambda _f: ValueError(msg),
        on_opt_state_type=lambda _f: TypeError(msg),
        on_missing_params=lambda _f: ValueError(msg),
        on_hyperparameter=lambda _f: ValueError(msg),
        on_pytree_structure=lambda f: (
            TypeError(msg) if f.is_type_error else ValueError(msg)
        ),
        on_state_lookup_key=lambda _f: KeyError(msg),
        on_shape_rank=lambda _f: ValueError(msg),
        on_array_coercion=lambda _f: TypeError(msg),
        on_linesearch=lambda f: TypeError(msg) if f.is_type_error else ValueError(msg),
        on_batch=lambda f: (
            TypeError(msg)
            if isinstance(to_optax_exception(f.errors.head), TypeError)
            else (
                KeyError(msg)
                if isinstance(to_optax_exception(f.errors.head), KeyError)
                else ValueError(msg)
            )
        ),
    )


def raise_optax_domain_error(err: ZeroOptaxDomainError) -> NoReturn:
    """Raise the boundary Python exception projected from `err`.

    Args:
        err: Pure `ZeroOptaxDomainError` value to project and raise.

    Raises:
        Exception: Upstream-compatible `ValueError`, `TypeError`, or `KeyError`.
    """
    raise to_optax_exception(err)


def raise_optax_boundary(res: Result[ZeroOptaxDomainError, _T]) -> _T:
    """Unwrap an `Ok` result at a public API boundary or raise the projected Optax exception.

    Args:
        res: Total `Result[ZeroOptaxDomainError, _T]` computation outcome.

    Returns:
        The unwrapped `_T` value when `res` is `Ok`.

    Raises:
        Exception: Projected `ValueError`, `TypeError`, or `KeyError` when `res` is `Err`.
    """
    if isinstance(res, Err):
        raise to_optax_exception(res.error)
    return res.value


def raise_optax_validation_boundary(
    val: Validation[NonEmpty[ZeroOptaxDomainError], _T],
) -> _T:
    """Unwrap a `Valid` outcome at a public API boundary or raise a projected batch exception.

    Args:
        val: Applicative `Validation[NonEmpty[ZeroOptaxDomainError], _T]` outcome.

    Returns:
        The unwrapped `_T` value when `val` is `Valid`.

    Raises:
        Exception: Projected exception for single or accumulated `NonEmpty` faults when `Invalid`.
    """
    if isinstance(val, Invalid):
        if len(val.errors.tail) == 0:
            raise to_optax_exception(val.errors.head)
        raise to_optax_exception(BatchZeroOptaxFault(errors=val.errors))
    return val.value


__all__ = [
    "ZERO_OPTAX_ERROR_EQ",
    "ZERO_OPTAX_ERROR_PRETTY",
    "ArrayCoercionDomainFault",
    "BatchZeroOptaxFault",
    "CompilerUpstreamDomainFault",
    "HyperparameterDomainFault",
    "IrUpstreamDomainFault",
    "LinesearchDomainFault",
    "MissingParamsDomainFault",
    "OptStateTypeDomainFault",
    "PyTreeStructureDomainFault",
    "ShapeRankDomainFault",
    "StateLookupKeyDomainFault",
    "ZeroOptaxDomainError",
    "fold_zero_optax_error",
    "format_zero_optax_error",
    "raise_optax_boundary",
    "raise_optax_domain_error",
    "raise_optax_validation_boundary",
    "to_optax_exception",
]
