"""ml-switcheroo-compiler v0.0.7 & ml-switcheroo-types v0.0.2 FrontendDialectContract, CheckedIso, and Codec witnesses for zero-optax."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    PureForwardFn,
    RNGDisciplineWitness,
    TensorTree,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.dtype import parse_dtype_result
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor, ensure_tensor
from ml_switcheroo_compiler.ops import add as _compiler_add
from ml_switcheroo_compiler.ops import array as _compiler_array
from ml_switcheroo_compiler.ops import matmul as _compiler_matmul
from ml_switcheroo_compiler.ops.random_stateless import (
    stateless_split as _stateless_split,
)
from ml_switcheroo_types import (
    SCALAR_TANGENT_EQ,
    SCALAR_TANGENT_MONOID,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    Codec,
    CodecError,
    Eq,
    Err,
    NonEmpty,
    Ok,
    PyTreeNodeTypeclass,
    Result,
    ScalarTangentElem,
    SpatialLayout,
    StateParadigm,
    TangentKind,
    TreeDef,
    Validation,
)
from ml_switcheroo_types import DType as Tier0DType
from zero_jax import Device as JaxDevice
from zero_jax._algebra.dialect import (
    ZERO_JAX_TENSOR_ISO as _RAW_ZERO_JAX_TENSOR_ISO,
)
from zero_jax.numpy import ndarray as JaxArray

ZERO_JAX_TENSOR_ISO: CheckedIso[JaxArray, Tensor] = _RAW_ZERO_JAX_TENSOR_ISO

_CANONICAL_OPTAX_DTYPE_MAP: dict[str, CompilerDType] = {
    "float64": CompilerDType.float64,
    "float32": CompilerDType.float32,
    "float16": CompilerDType.float16,
    "bfloat16": CompilerDType.bfloat16,
    "complex64": CompilerDType.complex64,
    "complex128": CompilerDType.complex128,
    "int64": CompilerDType.int64,
    "int32": CompilerDType.int32,
    "int16": CompilerDType.int16,
    "int8": CompilerDType.int8,
    "uint64": CompilerDType.uint64,
    "uint32": CompilerDType.uint32,
    "uint16": CompilerDType.uint16,
    "uint8": CompilerDType.uint8,
    "bool": CompilerDType.bool,
}


@dataclass(frozen=True, slots=True)
class PureOptaxTransformModule:
    """Pure functional PyTree module representation witnessing `StateParadigm.PURE_PYTREE`.

    Attributes:
        params: Immutable mapping of trainable parameter tensors.
        buffers: Immutable mapping of non-trainable optimizer state buffers.
        forward_fn: Pure forward transition function `(params, buffers, inputs) -> Result[..., (out, new_buffers)]`.
    """

    params: dict[str, Tensor]
    buffers: dict[str, Tensor]
    forward_fn: PureForwardFn


def jax_array_to_compiler_tensor(arr: JaxArray) -> Tensor:
    """Convert a `zero_jax.numpy.ndarray` (`JaxArray`) to a `ml_switcheroo_compiler.Tensor` via `ZERO_JAX_TENSOR_ISO`.

    Args:
        arr: Source `zero_jax` array instance.

    Returns:
        Underlying compiler `Tensor` preserving any active `ProxyTensor` tracing handle.
    """
    iso_res = ZERO_JAX_TENSOR_ISO.to_target(arr)
    if isinstance(iso_res, Ok):
        return iso_res.value
    return _compiler_array(arr.tolist(), dtype=_encode_optax_dtype(str(arr.dtype)))


def _optax_array_to_compiler_tensor(
    arr: JaxArray,
) -> Result[CompilerDomainError, Tensor]:
    """Lift a `JaxArray` into a canonical `ml_switcheroo_compiler.Tensor`.

    Args:
        arr: Frontend `JaxArray` instance.

    Returns:
        `Ok(Tensor)` or `Err(InvariantViolationFault)` for unsupported dtypes.
    """
    parsed = parse_dtype_result(str(arr.dtype))
    if isinstance(parsed, Err) or parsed.value.value not in _CANONICAL_OPTAX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_optax.tensor_iso",
                invariant="supported_numeric_dtype",
                context=f"Unsupported JaxArray dtype for compiler tensor conversion: {arr.dtype!r}",
            )
        )
    return ZERO_JAX_TENSOR_ISO.to_target(arr)


def _compiler_tensor_to_optax_array(
    tensor: Tensor,
) -> Result[CompilerDomainError, JaxArray]:
    """Project a canonical `ml_switcheroo_compiler.Tensor` into a `JaxArray`.

    Args:
        tensor: Compiler `Tensor` instance.

    Returns:
        `Ok(JaxArray)` or `Err(InvariantViolationFault)` for unsupported wire dtypes.
    """
    dt_val = tensor.dtype.value
    if dt_val not in _CANONICAL_OPTAX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_optax.tensor_iso",
                invariant="supported_compiler_tensor_dtype",
                context=f"Unsupported compiler Tensor dtype {dt_val!r} for JaxArray projection",
            )
        )
    return ZERO_JAX_TENSOR_ISO.from_target(tensor)


ZERO_OPTAX_TENSOR_ISO: CheckedIso[JaxArray, Tensor] = CheckedIso(
    to_target=_optax_array_to_compiler_tensor,
    from_target=_compiler_tensor_to_optax_array,
)


def _encode_optax_dtype(dtype_name: str) -> CompilerDType:
    """Encode a canonical `zero_optax` dtype name string into `CompilerDType`.

    Args:
        dtype_name: Canonical lowercase dtype name (e.g. `'float32'`).

    Returns:
        Corresponding compiler `DType` enum member.
    """
    normalized = dtype_name.strip().lower().removeprefix("dtype.")
    return _CANONICAL_OPTAX_DTYPE_MAP.get(normalized, CompilerDType.float32)


def _decode_optax_dtype(wire_dtype: CompilerDType) -> Result[CodecError, str]:
    """Decode a `CompilerDType` wire enum into a canonical `zero_optax` dtype string.

    Args:
        wire_dtype: Compiler `DType` enum value.

    Returns:
        `Ok` canonical dtype string or `Err(CodecError)`.
    """
    if wire_dtype.value not in _CANONICAL_OPTAX_DTYPE_MAP:
        return Err(
            CodecError(
                path=("dtype",),
                expected="supported Optax numeric DType",
                actual_description=str(wire_dtype.value),
                message=f"Unsupported Optax dtype {wire_dtype.value!r}",
            )
        )
    return Ok(str(wire_dtype.value))


ZERO_OPTAX_DTYPE_CODEC: Codec[CompilerDType, str] = Codec(
    encode=_encode_optax_dtype,
    decode=_decode_optax_dtype,
)


def _encode_optax_device(dev: JaxDevice) -> CompilerDevice:
    """Encode a `zero_jax.Device` into a `ml_switcheroo_compiler.core.device.Device`.

    Args:
        dev: Frontend `zero_jax.Device` instance.

    Returns:
        Canonical compiler `Device`.
    """
    return CompilerDevice(dev.platform, dev.id)


def _decode_optax_device(wire_dev: CompilerDevice) -> Result[CodecError, JaxDevice]:
    """Decode a `ml_switcheroo_compiler.core.device.Device` into a `zero_jax.Device`.

    Args:
        wire_dev: Compiler `Device` instance.

    Returns:
        `Ok(JaxDevice)` or `Err(CodecError)` if ordinal is negative.
    """
    if wire_dev.index < 0:
        return Err(
            CodecError(
                path=("device", "index"),
                expected="non-negative device ordinal",
                actual_description=str(wire_dev.index),
                message=f"Negative device ordinal {wire_dev.index}",
            )
        )
    return Ok(JaxDevice(platform=wire_dev.type, id=wire_dev.index))


ZERO_OPTAX_DEVICE_CODEC: Codec[CompilerDevice, JaxDevice] = Codec(
    encode=_encode_optax_device,
    decode=_decode_optax_device,
)


def _split_prng_key(
    key: JaxArray,
    num: int,
) -> Result[CompilerDomainError, tuple[JaxArray, ...]]:
    """Deterministically split a `zero_jax` PRNG key into `num` subkeys.

    Args:
        key: Frontend PRNG key `JaxArray` of shape `(2,)`.
        num: Positive number of subkeys to derive.

    Returns:
        `Ok` tuple of `num` subkey arrays or `Err(InvariantViolationFault)`.
    """
    if num <= 0 or key.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_optax.rng_discipline",
                invariant="valid_prng_split_request",
                context=f"Expected key.shape == (2,) and num >= 1, got shape={key.shape}, num={num}",
            )
        )
    key_tensor = jax_array_to_compiler_tensor(key)
    split_t = ensure_tensor(_stateless_split(key_tensor, num))
    return Ok(tuple(JaxArray(ensure_tensor(split_t[idx])) for idx in range(num)))


def _prng_to_canonical_seed(key: JaxArray) -> Result[CompilerDomainError, Tensor]:
    """Convert a `zero_jax` PRNG key `JaxArray` of shape `(2,)` into a canonical seed `Tensor`.

    Args:
        key: Frontend PRNG key `JaxArray`.

    Returns:
        `Ok` canonical seed `Tensor` or `Err(InvariantViolationFault)`.
    """
    if key.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_optax.rng_discipline",
                invariant="prng_key_shape_2",
                context=f"Expected PRNG key shape (2,), got {key.shape}",
            )
        )
    return Ok(jax_array_to_compiler_tensor(key))


def _prng_from_canonical_seed(
    seed_tensor: Tensor,
) -> Result[CompilerDomainError, JaxArray]:
    """Reconstruct a `zero_jax` PRNG key `JaxArray` from a canonical seed `Tensor` of shape `(2,)`.

    Args:
        seed_tensor: Canonical 2-element seed `Tensor`.

    Returns:
        `Ok` reconstructed PRNG key or `Err(InvariantViolationFault)`.
    """
    if seed_tensor.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_optax.rng_discipline",
                invariant="canonical_seed_shape_2",
                context=f"Expected canonical seed shape (2,), got {seed_tensor.shape}",
            )
        )
    return Ok(JaxArray(seed_tensor))


ZERO_OPTAX_RNG_WITNESS: RNGDisciplineWitness[JaxArray] = RNGDisciplineWitness(
    split_key=_split_prng_key,
    to_canonical_seed=_prng_to_canonical_seed,
    from_canonical_seed=_prng_from_canonical_seed,
)


def _extract_flat_tensor_dict(
    tree: TensorTree,
    subsystem: str,
) -> Result[CompilerDomainError, dict[str, Tensor]]:
    """Validate and extract a flat `dict[str, Tensor]` from a `TensorTree` mapping.

    Args:
        tree: Candidate `TensorTree` expected to be a string-keyed mapping of `Tensor` leaves.
        subsystem: Diagnostic label for error reporting.

    Returns:
        `Ok` tensor dictionary or `Err(InvariantViolationFault)`.
    """
    if not isinstance(tree, Mapping):
        return Err(
            InvariantViolationFault(
                subsystem=subsystem,
                invariant="expected_mapping_tensor_tree",
                context=f"Expected Mapping[str, Tensor], got {type(tree).__name__}",
            )
        )
    extracted: dict[str, Tensor] = {}
    for key, val in tree.items():
        if not isinstance(val, Tensor):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_tensor_leaf",
                    context=f"Key {key!r} did not hold a Tensor leaf",
                )
            )
        extracted[str(key)] = val
    return Ok(extracted)


def functionalize_optax_module(
    module: PureOptaxTransformModule,
) -> Result[CompilerDomainError, FunctionalizedModule[PureOptaxTransformModule]]:
    """Decompose a `PureOptaxTransformModule` into a `FunctionalizedModule` witness record.

    Args:
        module: Pure PyTree optimizer transform module instance.

    Returns:
        `Ok` functionalized module witness.
    """

    def _reconstruct(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
    ) -> Result[CompilerDomainError, PureOptaxTransformModule]:
        """Reconstruct `PureOptaxTransformModule` from updated parameter and buffer trees.

        Args:
            params_tree: Reconstructed trainable parameter tree.
            buffers_tree: Reconstructed non-trainable optimizer state buffer tree.

        Returns:
            `Ok` rebuilt module or `Err(InvariantViolationFault)`.
        """
        params_res = _extract_flat_tensor_dict(
            params_tree, "zero_optax.functionalize.params"
        )
        if isinstance(params_res, Err):
            return params_res
        buffers_res = _extract_flat_tensor_dict(
            buffers_tree, "zero_optax.functionalize.buffers"
        )
        if isinstance(buffers_res, Err):
            return buffers_res
        return Ok(
            PureOptaxTransformModule(
                params=params_res.value,
                buffers=buffers_res.value,
                forward_fn=module.forward_fn,
            )
        )

    return Ok(
        FunctionalizedModule(
            trainable_params=dict(module.params),
            non_trainable_buffers=dict(module.buffers),
            pure_forward=module.forward_fn,
            reconstruct=_reconstruct,
        )
    )


def _tensors_equal(lhs: Tensor, rhs: Tensor) -> bool:
    """Compare two `ml_switcheroo_compiler.Tensor` instances by shape, dtype, and eager values.

    Args:
        lhs: First compiler tensor.
        rhs: Second compiler tensor.

    Returns:
        True when shape, dtype, and element values are identical.
    """
    return bool(
        lhs.shape == rhs.shape
        and lhs.dtype == rhs.dtype
        and JaxArray(lhs).tolist() == JaxArray(rhs).tolist()
    )


def _arrays_equal(lhs: JaxArray, rhs: JaxArray) -> bool:
    """Compare two `JaxArray` instances by shape, dtype, and eager values.

    Args:
        lhs: First `JaxArray`.
        rhs: Second `JaxArray`.

    Returns:
        True when shape, dtype, and element values match.
    """
    return bool(
        lhs.shape == rhs.shape
        and str(lhs.dtype) == str(rhs.dtype)
        and lhs.tolist() == rhs.tolist()
    )


ZERO_OPTAX_ARRAY_EQ: Eq[JaxArray] = Eq(eq=_arrays_equal)
COMPILER_TENSOR_VALUE_EQ: Eq[Tensor] = Eq(eq=_tensors_equal)
ZERO_OPTAX_DTYPE_STR_EQ: Eq[str] = Eq(eq=lambda a, b: a == b)
ZERO_OPTAX_DEVICE_EQ: Eq[JaxDevice] = Eq(
    eq=lambda a, b: a.platform == b.platform and a.id == b.id
)

ZERO_OPTAX_EQUALITY_WITNESSES: DialectEqualityWitnesses[
    JaxArray, str, JaxDevice, JaxArray
] = DialectEqualityWitnesses(
    frontend_tensor_eq=ZERO_OPTAX_ARRAY_EQ,
    compiler_tensor_eq=COMPILER_TENSOR_VALUE_EQ,
    dtype_eq=ZERO_OPTAX_DTYPE_STR_EQ,
    device_eq=ZERO_OPTAX_DEVICE_EQ,
    rng_eq=ZERO_OPTAX_ARRAY_EQ,
)

ZERO_OPTAX_DIALECT_CONTRACT: FrontendDialectContract[
    JaxArray, str, JaxDevice, PureOptaxTransformModule, JaxArray
] = FrontendDialectContract(
    dialect_name="zero_optax",
    spatial_layout=SpatialLayout.NHWC,
    state_paradigm=StateParadigm.PURE_PYTREE,
    tensor_iso=ZERO_OPTAX_TENSOR_ISO,
    dtype_codec=ZERO_OPTAX_DTYPE_CODEC,
    device_codec=ZERO_OPTAX_DEVICE_CODEC,
    functionalize_module=functionalize_optax_module,
    rng_discipline=ZERO_OPTAX_RNG_WITNESS,
)


def _linear_pure_forward(
    params: TensorTree,
    buffers: TensorTree,
    inputs: tuple[Tensor, ...],
) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
    """Execute a pure affine forward pass `x @ w + b` for dialect law verification.

    Args:
        params: Mapping containing `'w'` and `'b'` parameter tensors.
        buffers: Mapping of non-trainable optimizer state buffers.
        inputs: Input tensor tuple `(x, ...)`.

    Returns:
        `Ok((output, buffers))` or `Err(InvariantViolationFault)`.
    """
    p_res = _extract_flat_tensor_dict(params, "zero_optax.sample_module.params")
    if isinstance(p_res, Err):
        return p_res
    if not inputs:
        return Err(
            InvariantViolationFault(
                subsystem="zero_optax.sample_module",
                invariant="non_empty_inputs",
                context="Expected at least one input tensor",
            )
        )
    prod = _compiler_matmul(inputs[0], p_res.value["w"])
    out = _compiler_add(prod, p_res.value["b"])
    return Ok((out, buffers))


def build_default_optax_dialect_samples() -> DialectLawSamples[
    JaxArray, str, JaxDevice, PureOptaxTransformModule, JaxArray
]:
    """Construct canonical sample values covering all five `FrontendDialectContract` law axes.

    Returns:
        Sample suite for `verify_frontend_dialect_laws`.
    """
    t_a = _compiler_array([[1.0, 2.0], [3.0, 4.0]], dtype=CompilerDType.float32)
    t_b = _compiler_array([10, 20, 30], dtype=CompilerDType.int32)
    t_w = _compiler_array([[0.5, -1.0], [1.5, 2.0]], dtype=CompilerDType.float32)
    t_bias = _compiler_array([0.25, -0.25], dtype=CompilerDType.float32)
    t_step = _compiler_array([1], dtype=CompilerDType.int32)
    arr_a = JaxArray(t_a)
    arr_b = JaxArray(t_b)
    key0 = JaxArray(_compiler_array([0, 0], dtype=CompilerDType.int32))
    key7 = JaxArray(_compiler_array([0, 7], dtype=CompilerDType.int32))
    sample_mod = PureOptaxTransformModule(
        params={"w": t_w, "b": t_bias},
        buffers={"step": t_step},
        forward_fn=_linear_pure_forward,
    )
    return DialectLawSamples(
        frontend_tensors=(arr_a, arr_b),
        compiler_tensors=(t_a, t_b),
        frontend_dtypes=("float32", "float64", "int32", "bool"),
        compiler_dtypes=(
            CompilerDType.float32,
            CompilerDType.float64,
            CompilerDType.int32,
            CompilerDType.bool,
        ),
        frontend_devices=(JaxDevice("cpu", 0), JaxDevice("cpu", 1)),
        compiler_devices=(CompilerDevice("cpu", 0), CompilerDevice("cpu", 1)),
        sample_modules=(sample_mod,),
        sample_inputs=(t_a,),
        sample_rngs=(key0, key7),
    )


def verify_zero_optax_dialect_contract() -> Validation[
    NonEmpty[CompilerDomainError], None
]:
    """Verify that `ZERO_OPTAX_DIALECT_CONTRACT` satisfies all `FrontendDialectContract` laws.

    Returns:
        `Valid(None)` when all isomorphism, codec, module, and RNG laws hold.
    """
    return verify_frontend_dialect_laws(
        ZERO_OPTAX_DIALECT_CONTRACT,
        ZERO_OPTAX_EQUALITY_WITNESSES,
        build_default_optax_dialect_samples(),
    )


__all__ = [
    "COMPILER_TENSOR_VALUE_EQ",
    "SCALAR_TANGENT_EQ",
    "SCALAR_TANGENT_MONOID",
    "TREE_DEF_EQ",
    "TREE_DEF_HASH",
    "TREE_DEF_PRETTY",
    "ZERO_OPTAX_ARRAY_EQ",
    "ZERO_OPTAX_DEVICE_CODEC",
    "ZERO_OPTAX_DEVICE_EQ",
    "ZERO_OPTAX_DIALECT_CONTRACT",
    "ZERO_OPTAX_DTYPE_CODEC",
    "ZERO_OPTAX_DTYPE_STR_EQ",
    "ZERO_OPTAX_EQUALITY_WITNESSES",
    "ZERO_OPTAX_RNG_WITNESS",
    "ZERO_OPTAX_TENSOR_ISO",
    "PureOptaxTransformModule",
    "PyTreeNodeTypeclass",
    "ScalarTangentElem",
    "SpatialLayout",
    "StateParadigm",
    "TangentKind",
    "Tier0DType",
    "TreeDef",
    "build_default_optax_dialect_samples",
    "functionalize_optax_module",
    "jax_array_to_compiler_tensor",
    "verify_zero_optax_dialect_contract",
]
