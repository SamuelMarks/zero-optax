"""PyTree traversal and typed tensor math helpers built on zero-jax and ml-switcheroo-compiler."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import TypeGuard, Union

from ml_switcheroo_compiler import ops
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.tensor import Tensor, ensure_tensor
from ml_switcheroo_compiler.ir.core import ensure_attr_val
from ml_switcheroo_compiler.ops.shape import indexing
from ml_switcheroo_compiler.ops.shape import reshape as shape_reshape
from ml_switcheroo_compiler.ops.unary.special import Cast as CastDTypeOp
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_compiler.transforms.autodiff import UnconnectedGradients
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import (
    VJPRuleCallable,
    register_vjp,
)
from ml_switcheroo_ir import AttributeValue, LogicalGraph, LogicalNode, SymNode
from zero_jax._types import ArrayLikeSpec as JaxArrayLikeSpec
from zero_jax.numpy import ndarray as JaxArray

from zero_optax._algebra.dialect import jax_array_to_compiler_tensor
from zero_optax._algebra.errors import (
    ArrayCoercionDomainFault,
    raise_optax_domain_error,
)
from zero_optax._types import (
    ArrayLike,
    ArrayLikeProtocol,
    CustomMappingChild,
    CustomMappingPyTreeProtocol,
    DTypeLike,
    DTypeLikeProtocol,
    FilterCallable,
    FilterPredicateProtocol,
    FilterSpec,
    MappableDataclassProtocol,
    MaskedNode,
    MaskOrFn,
    MaskTree,
    MetadataVariableLeafProtocol,
    NamedTupleProtocol,
    NestedScalarList,
    Params,
    PyTree,
    Scalar,
    ScalarOrSchedule,
    SerializedTensorLeaf,
    ShapeDtypeProtocol,
    TensorLeaf,
    ToListArrayProtocol,
    Updates,
    VariableLeafProtocol,
    is_filter_spec_object,
    is_mask_fn,
    to_filter_predicate,
)

as_tensor_obj = ensure_tensor


def concrete_dim(dim: int | str | SymNode) -> int:
    """Resolve a concrete or stringified tensor dimension into an `int`.

    Args:
        dim: Integer, numeric string, or symbolic dimension node.

    Returns:
        Concrete integer dimension size.
    """
    return dim if isinstance(dim, int) else int(str(dim))


def concrete_shape(t: Tensor | ShapeDtypeProtocol) -> tuple[int, ...]:
    """Extract a concrete `tuple[int, ...]` shape from a `Tensor` or `ShapeDtypeProtocol`.

    Args:
        t: Input tensor or shape-carrying array object.

    Returns:
        Tuple of concrete integer dimensions.
    """
    return tuple(concrete_dim(d) for d in t.shape)


INF: float = float("inf")
NEG_INF: float = float("-inf")
_VJP_NODE_COUNTER: itertools.count[int] = itertools.count(1)


def emit_ir_node(
    graph: LogicalGraph,
    op_type: str,
    inputs: list[str],
    shape_metadata: tuple[int, ...],
    attributes: Mapping[str, AttributeValue],
) -> str:
    """Emit a deterministic, collision-free backward IR node into `graph`.

    Args:
        graph: Active backward `LogicalGraph` being constructed.
        op_type: Canonical IR operation type identifier.
        inputs: Ordered list of input node identifier strings.
        shape_metadata: Concrete output shape tuple.
        attributes: Mapping of IR node attributes.

    Returns:
        Unique monotonically numbered node identifier string.
    """
    nid = f"{op_type.lower()}_vjp_{len(graph.nodes)}_{next(_VJP_NODE_COUNTER)}"
    graph.nodes[nid] = LogicalNode(
        id=nid,
        op_type=op_type,
        inputs=list(inputs),
        shape_metadata=shape_metadata,
        attributes={str(k): ensure_attr_val(v) for k, v in attributes.items()},
    )
    return nid


def _extract_node_shape(
    graph: LogicalGraph,
    node_id: str,
) -> tuple[int, ...]:
    """Extract static tuple shape metadata from a node or input spec in `graph`.

    Args:
        graph: Active logical IR graph.
        node_id: Identifier of the node or graph input to inspect.

    Returns:
        Tuple of integer dimensions.
    """
    matched_node = graph.nodes.get(node_id)
    in_spec = graph.input_specs.get(node_id)
    raw_shape = (
        matched_node.shape_metadata
        if matched_node is not None
        else (in_spec.shape if in_spec is not None else None)
    )
    return (
        tuple(int(d) for d in raw_shape if isinstance(d, int))
        if isinstance(raw_shape, tuple)
        else ()
    )


def _expand_reduced_cotangent(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
    inp_shape: tuple[int, ...],
) -> tuple[str, int]:
    """Expand reduced axes on `cotangent` and compute the number of reduced elements.

    Args:
        graph: Active backward IR graph.
        node: Forward reduction `LogicalNode` (`Sum`, `Mean`, `Max`, `Min`).
        cotangent: Incoming cotangent node ID.
        inp_shape: Static shape of the forward reduction input tensor.

    Returns:
        Tuple `(expanded_cotangent_id, num_reduced_elements)`.
    """
    raw_axis = node.attributes.get("axes", node.attributes.get("axis"))
    keepdims = bool(node.attributes.get("keepdims", False))
    cur = cotangent
    num_reduced = 1
    ndim = len(inp_shape)
    if raw_axis is None:
        for dim in inp_shape:
            num_reduced *= max(1, dim)
    else:
        raw_seq = raw_axis if isinstance(raw_axis, (list, tuple)) else [raw_axis]
        axes_list = sorted(
            (int(a) if int(a) >= 0 else ndim + int(a))
            for a in raw_seq
            if isinstance(a, int)
        )
        for ax in axes_list:
            num_reduced *= max(1, inp_shape[ax])
            if not keepdims:
                cur = emit_ir_node(
                    graph,
                    "ExpandDims",
                    [cur],
                    shape_metadata=inp_shape,
                    attributes={"axis": ax},
                )
    return cur, max(1, num_reduced)


def _mean_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str]:
    """Compute the VJP of `Mean` / `ReduceMean` dividing by the reduced element count.

    Args:
        graph: Active backward IR graph.
        node: Forward `Mean` or `ReduceMean` node.
        cotangent: Incoming cotangent node ID.

    Returns:
        Single-element tuple containing the scaled broadcasted gradient node ID.
    """
    inp_id = node.inputs[0]
    inp_shape = _extract_node_shape(graph, inp_id)
    cur, count = _expand_reduced_cotangent(graph, node, cotangent, inp_shape)
    bcast = emit_ir_node(
        graph,
        "BroadcastLike",
        [cur, inp_id],
        shape_metadata=inp_shape,
        attributes={"target_id": inp_id},
    )
    denom = emit_ir_node(
        graph,
        "Constant",
        [],
        shape_metadata=(),
        attributes={"value": float(count)},
    )
    scaled = emit_ir_node(
        graph,
        "Divide",
        [bcast, denom],
        shape_metadata=inp_shape,
        attributes={},
    )
    return (scaled,)


def _extrema_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str]:
    """Compute the VJP of `Max` / `ReduceMax` / `Min` / `ReduceMin` splitting ties evenly.

    Args:
        graph: Active backward IR graph.
        node: Forward extremum reduction node.
        cotangent: Incoming cotangent node ID.

    Returns:
        Single-element tuple containing the extremum-routed gradient node ID.
    """
    inp_id = node.inputs[0]
    inp_shape = _extract_node_shape(graph, inp_id)
    cur_cot, _ = _expand_reduced_cotangent(graph, node, cotangent, inp_shape)
    cur_out, _ = _expand_reduced_cotangent(graph, node, node.id, inp_shape)
    bcast_cot = emit_ir_node(
        graph,
        "BroadcastLike",
        [cur_cot, inp_id],
        shape_metadata=inp_shape,
        attributes={"target_id": inp_id},
    )
    bcast_out = emit_ir_node(
        graph,
        "BroadcastLike",
        [cur_out, inp_id],
        shape_metadata=inp_shape,
        attributes={"target_id": inp_id},
    )
    eq_mask = emit_ir_node(
        graph,
        "Equal",
        [inp_id, bcast_out],
        shape_metadata=inp_shape,
        attributes={},
    )
    zero_c = emit_ir_node(
        graph,
        "Constant",
        [],
        shape_metadata=(),
        attributes={"value": 0.0},
    )
    routed = emit_ir_node(
        graph,
        "Where",
        [eq_mask, bcast_cot, zero_c],
        shape_metadata=inp_shape,
        attributes={},
    )
    return (routed,)


def _bcast_reduce_to_input(
    graph: LogicalGraph,
    adj_id: str,
    inp_id: str,
) -> str:
    """Reduce broadcasted axes of `adj_id` to match the shape of `inp_id`.

    Args:
        graph: Active backward IR graph.
        adj_id: Raw gradient node ID.
        inp_id: Forward input node ID whose shape should be matched.

    Returns:
        Shape-aligned gradient node ID.
    """
    inp_shape = _extract_node_shape(graph, inp_id)
    node_id: str = str(
        emit_ir_node(
            graph,
            "BroadcastReduce",
            [adj_id, inp_id],
            shape_metadata=inp_shape,
            attributes={"target_id": inp_id},
        )
    )
    return node_id


def _maximum_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str, str]:
    """Compute the VJP of `Maximum(x, y)` with broadcast reduction on both inputs.

    Args:
        graph: Active backward IR graph.
        node: Forward `Maximum` node.
        cotangent: Incoming cotangent node ID.

    Returns:
        Tuple `(grad_x, grad_y)`.
    """
    x_id, y_id = node.inputs[0], node.inputs[1]
    out_shape = _extract_node_shape(graph, node.id)
    cond = emit_ir_node(
        graph,
        "GreaterEqual",
        [x_id, y_id],
        shape_metadata=out_shape,
        attributes={},
    )
    zero_c = emit_ir_node(
        graph,
        "Constant",
        [],
        shape_metadata=(),
        attributes={"value": 0.0},
    )
    gx = emit_ir_node(
        graph,
        "Where",
        [cond, cotangent, zero_c],
        shape_metadata=out_shape,
        attributes={},
    )
    gy = emit_ir_node(
        graph,
        "Where",
        [cond, zero_c, cotangent],
        shape_metadata=out_shape,
        attributes={},
    )
    return (
        _bcast_reduce_to_input(graph, gx, x_id),
        _bcast_reduce_to_input(graph, gy, y_id),
    )


def _minimum_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str, str]:
    """Compute the VJP of `Minimum(x, y)` with broadcast reduction on both inputs.

    Args:
        graph: Active backward IR graph.
        node: Forward `Minimum` node.
        cotangent: Incoming cotangent node ID.

    Returns:
        Tuple `(grad_x, grad_y)`.
    """
    x_id, y_id = node.inputs[0], node.inputs[1]
    out_shape = _extract_node_shape(graph, node.id)
    cond = emit_ir_node(
        graph,
        "LessEqual",
        [x_id, y_id],
        shape_metadata=out_shape,
        attributes={},
    )
    zero_c = emit_ir_node(
        graph,
        "Constant",
        [],
        shape_metadata=(),
        attributes={"value": 0.0},
    )
    gx = emit_ir_node(
        graph,
        "Where",
        [cond, cotangent, zero_c],
        shape_metadata=out_shape,
        attributes={},
    )
    gy = emit_ir_node(
        graph,
        "Where",
        [cond, zero_c, cotangent],
        shape_metadata=out_shape,
        attributes={},
    )
    return (
        _bcast_reduce_to_input(graph, gx, x_id),
        _bcast_reduce_to_input(graph, gy, y_id),
    )


def _zero_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[UnconnectedGradients, ...]:
    """Return zero gradients for non-differentiable creation, comparison, and piecewise step ops.

    Args:
        graph: Active backward IR graph.
        node: Non-differentiable forward node.
        cotangent: Incoming cotangent node ID.

    Returns:
        Tuple of `UnconnectedGradients.ZERO` matching `len(node.inputs)`.
    """
    del graph, cotangent
    return tuple(UnconnectedGradients.ZERO for _ in node.inputs)


def _bind_vjp_witness(op_name: str, rule: VJPRuleCallable) -> None:
    """Idempotently register `rule` via `register_vjp(..., strict=False)` without clobbering canonical compiler VJPs.

    Args:
        op_name: Canonical IR operation name.
        rule: Vector-Jacobian Product rule callable.
    """
    register_vjp(op_name, strict=False)(rule)


def _register_autodiff_vjp_rules() -> None:
    """Register idempotent VJP rules for `zero_optax` ops not already in `_CANONICAL_BUILTIN_VJPS`."""
    unary_and_reduce_rules: tuple[tuple[str, VJPRuleCallable], ...] = (
        ("Mean", _mean_vjp_rule),
        ("Max", _extrema_vjp_rule),
        ("Min", _extrema_vjp_rule),
        ("Maximum", _maximum_vjp_rule),
        ("Minimum", _minimum_vjp_rule),
    )
    for op_name, vjp_fn in unary_and_reduce_rules:
        _bind_vjp_witness(op_name, vjp_fn)
    for non_diff_op in (
        "Full",
        "Eye",
        "Equal",
        "NotEqual",
        "Greater",
        "GreaterEqual",
        "Less",
        "LessEqual",
        "LogicalAnd",
        "LogicalOr",
        "LogicalNot",
        "IsNaN",
        "IsInf",
        "IsFinite",
        "Floor",
        "Ceil",
        "Round",
    ):
        _bind_vjp_witness(non_diff_op, _zero_vjp_rule)


_register_autodiff_vjp_rules()


def _resolve_dtype(dtype: DTypeLike) -> DType | None:
    """Resolve a `DTypeLike` value into an `ml_switcheroo_ir` `DType` enum or None.

    Args:
        dtype: Optional `DType`, string name, or Python numeric type.

    Returns:
        Resolved `DType` instance or None.
    """
    if dtype is None or isinstance(dtype, DType):
        return dtype
    if isinstance(dtype, DTypeLikeProtocol):
        return DType(dtype.name)
    if isinstance(dtype, str):
        clean = dtype[6:] if dtype.startswith("DType.") else dtype
        return DType(clean)
    if dtype is bool:
        return DType("bool")
    if dtype is float:
        return DType.float32
    return DType.int32


def _extract_array_dtype(
    val: ArrayLikeProtocol | ToListArrayProtocol,
    override_dtype: DTypeLike,
) -> DType | None:
    """Resolve the target `DType` for an `ArrayLikeProtocol` or `ToListArrayProtocol` value.

    Args:
        val: Array-like object with a `.dtype` property.
        override_dtype: Optional explicit override dtype.

    Returns:
        Resolved `DType` or None.
    """
    if override_dtype is not None:
        return _resolve_dtype(override_dtype)
    raw_dt = val.dtype
    if isinstance(raw_dt, DType):
        return raw_dt
    return _resolve_dtype(str(raw_dt) if raw_dt is not None else None)


RawNestedScalar = Union[Tensor, int, float, bool, Sequence["RawNestedScalar"]]


def _to_raw_array_input(
    val: ArrayLike | JaxArrayLikeSpec | NestedScalarList,
) -> RawNestedScalar:
    """Recursively unwrap an `ArrayLike` into a `Tensor`, scalar, or nested sequence of scalars.

    Args:
        val: Input `ArrayLike` value.

    Returns:
        Unwrapped `Tensor`, scalar, or nested list of scalars.

    Raises:
        TypeError: If `val` is not a supported `ArrayLike` value.
    """
    if isinstance(val, (int, float, bool)):
        return val
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return [_to_raw_array_input(item) for item in val]
    raise_optax_domain_error(
        ArrayCoercionDomainFault(
            actual_type=repr(type(val)),
            detail=f"Unsupported ArrayLike input type: {type(val)!r}.",
        )
    )


def asarray(val: ArrayLike, dtype: DTypeLike = None) -> Tensor:
    """Convert an `ArrayLike` value into an `ml-switcheroo-compiler` `Tensor`.

    Preserves `zero_jax.numpy.ndarray` (`JaxArray`) and traced `ProxyTensor` graphs
    directly without `.tolist()` host copies so `zero_jax.grad` and `zero_jax.jit`
    trace seamlessly through all `zero-optax` losses and transformations.

    Args:
        val: Input tensor, scalar, variable leaf, `zero_jax` array, or nested sequence.
        dtype: Optional target data type.

    Returns:
        Converted `Tensor` instance.
    """
    if isinstance(val, VariableLeafProtocol):
        val = val.value
    target_dtype = _resolve_dtype(dtype)
    if isinstance(val, JaxArray):
        raw_tensor = jax_array_to_compiler_tensor(val)
        if target_dtype is None or raw_tensor.dtype == target_dtype:
            return _stamp_traced_shape(raw_tensor)
        return _stamp_traced_shape(
            as_tensor_obj(CastDTypeOp()(raw_tensor, dtype=target_dtype.value))
        )
    if isinstance(val, Tensor):
        if target_dtype is None or val.dtype == target_dtype:
            return _stamp_traced_shape(val)
        return _stamp_traced_shape(
            as_tensor_obj(CastDTypeOp()(val, dtype=target_dtype.value))
        )
    if (
        isinstance(val, (list, tuple))
        and len(val) > 0
        and any(
            isinstance(item, (JaxArray, Tensor, VariableLeafProtocol)) for item in val
        )
    ):
        return stack([asarray(item, dtype=target_dtype) for item in val], axis=0)
    if isinstance(val, ArrayLikeProtocol):
        return _stamp_traced_shape(
            as_tensor_obj(
                ops.asarray(
                    _to_raw_array_input(val.tolist()),
                    dtype=_extract_array_dtype(val, dtype),
                )
            )
        )
    if isinstance(val, ToListArrayProtocol):
        flat_list: list[int | float | bool] = [
            float(x.real) if isinstance(x, complex) else x for x in val.to_list()
        ]
        flat_tensor = _stamp_traced_shape(
            as_tensor_obj(
                ops.asarray(flat_list, dtype=_extract_array_dtype(val, dtype))
            )
        )
        return _stamp_traced_shape(
            as_tensor_obj(
                shape_reshape.Reshape()(flat_tensor, newshape=tuple(val.shape))
            )
        )
    return _stamp_traced_shape(
        as_tensor_obj(ops.asarray(_to_raw_array_input(val), dtype=target_dtype))
    )


def zeros(shape: int | Sequence[int], dtype: DTypeLike = None) -> Tensor:
    """Create a Tensor filled with zeros.

    Args:
        shape: Integer dimension or sequence of dimensions.
        dtype: Optional target data type.

    Returns:
        Zero-initialized Tensor of the requested shape.
    """
    norm_shape: tuple[int, ...] = (shape,) if isinstance(shape, int) else tuple(shape)
    return _stamp_traced_shape(
        as_tensor_obj(ops.zeros(norm_shape, dtype=_resolve_dtype(dtype)))
    )


def zeros_like(x: ArrayLike, dtype: DTypeLike = None) -> Tensor:
    """Create a Tensor of zeros with the same shape and dtype as the input.

    Args:
        x: Reference array or tensor.
        dtype: Optional override data type.

    Returns:
        Zero-initialized Tensor matching the shape of `x`.
    """
    t = asarray(x)
    target_dtype: DTypeLike = t.dtype if dtype is None else dtype
    return _stamp_traced_shape(
        as_tensor_obj(ops.zeros_like(t, dtype=_resolve_dtype(target_dtype)))
    )


def ones(shape: int | Sequence[int], dtype: DTypeLike = None) -> Tensor:
    """Create a Tensor filled with ones.

    Args:
        shape: Integer dimension or sequence of dimensions.
        dtype: Optional target data type.

    Returns:
        One-initialized Tensor of the requested shape.
    """
    norm_shape: tuple[int, ...] = (shape,) if isinstance(shape, int) else tuple(shape)
    return _stamp_traced_shape(
        as_tensor_obj(ops.ones(norm_shape, dtype=_resolve_dtype(dtype)))
    )


def ones_like(x: ArrayLike, dtype: DTypeLike = None) -> Tensor:
    """Create a Tensor of ones with the same shape and dtype as the input.

    Args:
        x: Reference array or tensor.
        dtype: Optional override data type.

    Returns:
        One-initialized Tensor matching the shape of `x`.
    """
    t = asarray(x)
    target_dtype: DTypeLike = t.dtype if dtype is None else dtype
    return _stamp_traced_shape(
        as_tensor_obj(ops.ones_like(t, dtype=_resolve_dtype(target_dtype)))
    )


def full_like(x: ArrayLike, fill_value: float | int, dtype: DTypeLike = None) -> Tensor:
    """Create a Tensor filled with a scalar value matching the shape of `x`.

    Args:
        x: Reference array or tensor.
        fill_value: Scalar constant to fill the tensor with.
        dtype: Optional override data type.

    Returns:
        Constant-filled Tensor matching the shape of `x`.
    """
    t = asarray(x)
    target_dtype: DTypeLike = t.dtype if dtype is None else dtype
    return _stamp_traced_shape(
        as_tensor_obj(ops.full_like(t, fill_value, dtype=_resolve_dtype(target_dtype)))
    )


def arange(start: int, stop: int | None = None, step: int = 1) -> Tensor:
    """Create a 1D Tensor of evenly spaced values within a given interval.

    Args:
        start: Start of interval (or stop if `stop` is None).
        stop: End of interval.
        step: Spacing between values.

    Returns:
        1D Tensor of sequential values.
    """
    if stop is None:
        return _stamp_traced_shape(
            as_tensor_obj(ops.arange(0, start, step, dtype=DType.int32))
        )
    return _stamp_traced_shape(
        as_tensor_obj(ops.arange(start, stop, step, dtype=DType.int32))
    )


def _stamp_traced_shape(out: Tensor) -> Tensor:
    """Attach concrete `out.shape` onto the active traced `LogicalNode` when tracing.

    Args:
        out: Newly emitted compiler `Tensor`.

    Returns:
        Unmodified `out` `Tensor` with `shape_metadata` populated on its active graph node.
    """
    active_g = _tracer.active_graph
    if (
        isinstance(out.data, ProxyTensor)
        and active_g is not None
        and out.data.id in active_g.nodes
    ):
        active_g.nodes[out.data.id].shape_metadata = concrete_shape(out)
    return out


def where(condition: ArrayLike, x: ArrayLike, y: ArrayLike) -> Tensor:
    """Select elements from `x` or `y` depending on `condition`.

    Args:
        condition: Boolean mask tensor or scalar.
        x: Values selected where `condition` is True.
        y: Values selected where `condition` is False.

    Returns:
        Tensor with selected elements.
    """
    x_t = asarray(x)
    y_t = asarray(y)
    out_t = as_tensor_obj(indexing.where(asarray(condition), x_t, y_t))
    out_t._dtype = (
        y_t.dtype
        if ("float" in y_t.dtype.value and "float" not in x_t.dtype.value)
        else x_t.dtype
    )
    return _stamp_traced_shape(out_t)


def maximum(x: ArrayLike, y: ArrayLike) -> Tensor:
    """Compute element-wise maximum of two array-like inputs.

    Args:
        x: First input tensor or scalar.
        y: Second input tensor or scalar.

    Returns:
        Element-wise maximum Tensor.
    """
    return _stamp_traced_shape(as_tensor_obj(ops.maximum(asarray(x), asarray(y))))


def minimum(x: ArrayLike, y: ArrayLike) -> Tensor:
    """Compute element-wise minimum of two array-like inputs.

    Args:
        x: First input tensor or scalar.
        y: Second input tensor or scalar.

    Returns:
        Element-wise minimum Tensor.
    """
    return _stamp_traced_shape(as_tensor_obj(ops.minimum(asarray(x), asarray(y))))


def clip(
    x: ArrayLike,
    a_min: ArrayLike | None = None,
    a_max: ArrayLike | None = None,
) -> Tensor:
    """Clip (limit) the values in an array between `a_min` and `a_max`.

    Args:
        x: Input tensor or scalar.
        a_min: Optional minimum value bound.
        a_max: Optional maximum value bound.

    Returns:
        Clipped Tensor.
    """
    out = asarray(x)
    if a_min is not None:
        out = maximum(out, a_min)
    if a_max is not None:
        out = minimum(out, a_max)
    return out


def abs_val(x: ArrayLike) -> Tensor:
    """Compute element-wise absolute value.

    Args:
        x: Input tensor or scalar.

    Returns:
        Element-wise absolute value Tensor.
    """
    return as_tensor_obj(ops.abs(asarray(x)))


abs_tensor = abs_val


def exp(x: ArrayLike) -> Tensor:
    """Compute element-wise exponential.

    Args:
        x: Input tensor or scalar.

    Returns:
        Element-wise exponential Tensor.
    """
    return as_tensor_obj(ops.exp(asarray(x)))


def log(x: ArrayLike) -> Tensor:
    """Compute element-wise natural logarithm.

    Args:
        x: Input tensor or scalar.

    Returns:
        Element-wise natural logarithm Tensor.
    """
    return as_tensor_obj(ops.log(asarray(x)))


def log1p(x: ArrayLike) -> Tensor:
    """Compute element-wise log(1 + x) accurately for small x.

    Args:
        x: Input tensor or scalar.

    Returns:
        Element-wise log(1 + x) Tensor.
    """
    return as_tensor_obj(ops.log1p(asarray(x)))


def sqrt(x: ArrayLike) -> Tensor:
    """Compute element-wise non-negative square root.

    Args:
        x: Input tensor or scalar.

    Returns:
        Element-wise square root Tensor.
    """
    return as_tensor_obj(ops.sqrt(asarray(x)))


def sign(x: ArrayLike) -> Tensor:
    """Compute element-wise sign indication (-1, 0, +1).

    Args:
        x: Input tensor or scalar.

    Returns:
        Element-wise sign Tensor.
    """
    return as_tensor_obj(ops.sign(asarray(x)))


def cos(x: ArrayLike) -> Tensor:
    """Compute element-wise cosine.

    Args:
        x: Input tensor or scalar in radians.

    Returns:
        Element-wise cosine Tensor.
    """
    return as_tensor_obj(ops.cos(asarray(x)))


def sin(x: ArrayLike) -> Tensor:
    """Compute element-wise sine.

    Args:
        x: Input tensor or scalar in radians.

    Returns:
        Element-wise sine Tensor.
    """
    return as_tensor_obj(ops.sin(asarray(x)))


def floor(x: ArrayLike) -> Tensor:
    """Compute element-wise largest integer less than or equal to `x`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Element-wise floor Tensor.
    """
    return as_tensor_obj(ops.floor(asarray(x)))


def power(x: ArrayLike, exponent: ArrayLike) -> Tensor:
    """Raise elements of `x` to powers from `exponent` element-wise.

    Args:
        x: Base tensor or scalar.
        exponent: Exponent tensor or scalar.

    Returns:
        Element-wise `x ** exponent` Tensor.
    """
    return as_tensor_obj(ops.power(asarray(x), asarray(exponent)))


def concatenate(tensors: Sequence[ArrayLike], axis: int = 0) -> Tensor:
    """Join a sequence of tensors along an existing axis.

    Args:
        tensors: Non-empty sequence of tensors with matching shapes except in `axis`.
        axis: The axis along which the tensors will be joined.

    Returns:
        Concatenated Tensor.
    """
    t_list = [asarray(t) for t in tensors]
    norm_ax = axis if (axis >= 0 or not t_list) else t_list[0].ndim + axis
    return _stamp_traced_shape(as_tensor_obj(ops.concatenate(t_list, axis=norm_ax)))


def stack(tensors: Sequence[ArrayLike], axis: int = 0) -> Tensor:
    """Join a sequence of tensors along a new axis.

    Args:
        tensors: Non-empty sequence of tensors with identical shapes.
        axis: The axis in the result tensor along which the input tensors are stacked.

    Returns:
        Stacked Tensor.
    """
    t_list = [asarray(t) for t in tensors]
    if any(isinstance(t.data, ProxyTensor) for t in t_list) or _tracer.is_tracing:
        out_ndim = t_list[0].ndim + 1
        norm_ax = axis if axis >= 0 else out_ndim + axis
        expanded = [expand_dims(t, norm_ax) for t in t_list]
        return concatenate(expanded, axis=norm_ax)
    return as_tensor_obj(ops.stack(t_list, axis=axis))


def sigmoid(x: ArrayLike) -> Tensor:
    """Compute numerically stable element-wise logistic sigmoid.

    Args:
        x: Input tensor or scalar.

    Returns:
        Sigmoid probability Tensor in [0, 1].
    """
    t = asarray(x)
    neg_abs = -abs_val(t)
    exp_neg = exp(neg_abs)
    denom = 1.0 + exp_neg
    pos_sig = 1.0 / denom
    neg_sig = exp_neg / denom
    return where(t >= 0.0, pos_sig, neg_sig)


def reduce_sum(
    x: ArrayLike,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Compute sum of tensor elements over a given axis or axes.

    Args:
        x: Input tensor or array-like.
        axis: Axis or tuple of axes along which a sum is performed.
        keepdims: If True, reduced axes are left with size one.

    Returns:
        Reduced sum Tensor.
    """
    t = asarray(x)
    if (isinstance(t.data, ProxyTensor) or _tracer.is_tracing) and axis is not None:
        if not keepdims:
            return squeeze(reduce_sum(t, axis=axis, keepdims=True), axis=axis)
        if isinstance(axis, tuple):
            cur = t
            for ax in sorted(a if a >= 0 else t.ndim + a for a in axis):
                cur = _stamp_traced_shape(
                    as_tensor_obj(ops.sum(cur, axis=ax, keepdims=True))
                )
            return cur
    norm_axis: int | tuple[int, ...] | None = (
        (t.ndim + axis if axis < 0 else axis) if isinstance(axis, int) else axis
    )
    return _stamp_traced_shape(
        as_tensor_obj(ops.sum(t, axis=norm_axis, keepdims=keepdims))
    )


def sum_to_Float(x: ArrayLike) -> Tensor:
    """Compute the scalar floating-point sum of all elements in `x`.

    Args:
        x: Input tensor or array-like.

    Returns:
        Scalar floating-point sum Tensor.
    """
    return reduce_sum(asarray(x, dtype="float32"))


def reduce_mean(
    x: ArrayLike,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Compute arithmetic mean of tensor elements over a given axis or axes.

    Args:
        x: Input tensor or array-like.
        axis: Axis or tuple of axes along which the mean is computed.
        keepdims: If True, reduced axes are left with size one.

    Returns:
        Reduced mean Tensor.
    """
    t = asarray(x)
    norm_axis: int | tuple[int, ...] | None = (
        (t.ndim + axis if axis < 0 else axis) if isinstance(axis, int) else axis
    )
    return _stamp_traced_shape(
        as_tensor_obj(ops.mean(t, axis=norm_axis, keepdims=keepdims))
    )


mean_axis = reduce_mean


def reduce_max(
    x: ArrayLike,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Compute maximum of tensor elements over a given axis or axes.

    Args:
        x: Input tensor or array-like.
        axis: Axis or tuple of axes along which the maximum is computed.
        keepdims: If True, reduced axes are left with size one.

    Returns:
        Reduced maximum Tensor.
    """
    t = asarray(x)
    norm_axis: int | tuple[int, ...] | None = (
        (t.ndim + axis if axis < 0 else axis) if isinstance(axis, int) else axis
    )
    return _stamp_traced_shape(
        as_tensor_obj(ops.max(t, axis=norm_axis, keepdims=keepdims))
    )


def reduce_min(
    x: ArrayLike,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Compute minimum of tensor elements over a given axis or axes.

    Args:
        x: Input tensor or array-like.
        axis: Axis or tuple of axes along which the minimum is computed.
        keepdims: If True, reduced axes are left with size one.

    Returns:
        Reduced minimum Tensor.
    """
    t = asarray(x)
    norm_axis: int | tuple[int, ...] | None = (
        (t.ndim + axis if axis < 0 else axis) if isinstance(axis, int) else axis
    )
    return _stamp_traced_shape(
        as_tensor_obj(ops.min(t, axis=norm_axis, keepdims=keepdims))
    )


def matmul_gram(x: ArrayLike) -> Tensor:
    """Compute the 2D Gram similarity matrix `x @ x.T`.

    Args:
        x: 2D input tensor of shape `(B, D)`.

    Returns:
        2D similarity Tensor of shape `(B, B)`.
    """
    t = asarray(x)
    t_trans = _stamp_traced_shape(as_tensor_obj(shape_reshape.Transpose()(t)))
    return _stamp_traced_shape(as_tensor_obj(ops.matmul(t, t_trans)))


def expand_dims(x: ArrayLike, axis: int) -> Tensor:
    """Expand the shape of a tensor by inserting a new axis of length 1.

    Args:
        x: Input tensor or array-like.
        axis: Position in the expanded axes where the new axis is placed.

    Returns:
        Tensor with expanded dimensions.
    """
    t = asarray(x)
    norm_ax = axis if axis >= 0 else (t.ndim + 1 + axis)
    return _stamp_traced_shape(as_tensor_obj(ops.expand_dims(t, axis=norm_ax)))


def squeeze(x: ArrayLike, axis: int | tuple[int, ...] | None = None) -> Tensor:
    """Remove axes of length one from `x`.

    Args:
        x: Input tensor or array-like.
        axis: Selects a subset of the entries of length one in the shape.

    Returns:
        Squeezed Tensor.
    """
    t = asarray(x)
    if (isinstance(t.data, ProxyTensor) or _tracer.is_tracing) and isinstance(
        axis, tuple
    ):
        cur = t
        for ax in sorted((a if a >= 0 else t.ndim + a for a in axis), reverse=True):
            cur = _stamp_traced_shape(as_tensor_obj(ops.squeeze(cur, axis=ax)))
        return cur
    norm_axis: int | tuple[int, ...] | None = (
        (t.ndim + axis if axis < 0 else axis) if isinstance(axis, int) else axis
    )
    return _stamp_traced_shape(as_tensor_obj(ops.squeeze(t, axis=norm_axis)))


def take_along_axis(arr: ArrayLike, indices: ArrayLike, axis: int) -> Tensor:
    """Take values from the input tensor by matching 1D index and data slices.

    Uses differentiable mask-gather operations when `axis` is the last dimension
    during compiler tracing so `zero_jax.grad` differentiates through indexed losses.

    Args:
        arr: Source tensor.
        indices: Indices to take along each 1D slice of `arr`.
        axis: The axis to take 1D slices along.

    Returns:
        Indexed result wrapped as a Tensor.
    """
    arr_t = asarray(arr)
    idx_t = asarray(indices)
    ndim = arr_t.ndim
    norm_ax = axis if axis >= 0 else ndim + axis
    if (
        (isinstance(arr_t.data, ProxyTensor) or _tracer.is_tracing)
        and ndim >= 1
        and norm_ax == ndim - 1
        and 0 not in arr_t.shape
    ):
        arr_shape = concrete_shape(arr_t)
        idx_shape = concrete_shape(idx_t)
        dim_k = arr_shape[-1]
        dim_m = idx_shape[-1]
        k_range = reshape(arange(dim_k), (1,) * ndim + (dim_k,))
        idx_exp = expand_dims(idx_t, -1)
        one_hot = idx_exp == k_range
        arr_exp = expand_dims(arr_t, ndim - 1)
        if dim_m > 1:
            arr_exp = concatenate([arr_exp] * dim_m, axis=ndim - 1)
        return reduce_sum(where(one_hot, arr_exp, 0.0), axis=-1)
    raw = indexing.take_along_axis(arr_t, idx_t, axis=axis)
    return asarray(as_tensor_obj(raw))


def reshape(x: ArrayLike, newshape: Sequence[int]) -> Tensor:
    """Give a new shape to a tensor without changing its data.

    Args:
        x: Input tensor to be reshaped.
        newshape: New shape tuple or sequence of ints.

    Returns:
        Reshaped Tensor.
    """
    return _stamp_traced_shape(
        as_tensor_obj(shape_reshape.Reshape()(asarray(x), newshape=tuple(newshape)))
    )


LeafFn1 = Callable[[TensorLeaf], TensorLeaf]
LeafFn2 = Callable[[TensorLeaf, TensorLeaf], TensorLeaf]
LeafFn3 = Callable[[TensorLeaf, TensorLeaf, TensorLeaf], TensorLeaf]
LeafFn4 = Callable[[TensorLeaf, TensorLeaf, TensorLeaf, TensorLeaf], TensorLeaf]
LeafFn = Union[LeafFn1, LeafFn2, LeafFn3, LeafFn4]


def _is_leaf_fn1(fn: LeafFn, n_extra: int) -> TypeGuard[LeafFn1]:
    """Narrow `fn` to `LeafFn1` when `n_extra == 0`.

    Args:
        fn: Leaf transformation callable.
        n_extra: Number of extra leaf arguments beyond the first.

    Returns:
        True if `n_extra == 0`.
    """
    del fn
    return n_extra == 0


def _is_leaf_fn2(fn: LeafFn, n_extra: int) -> TypeGuard[LeafFn2]:
    """Narrow `fn` to `LeafFn2` when `n_extra == 1`.

    Args:
        fn: Leaf transformation callable.
        n_extra: Number of extra leaf arguments beyond the first.

    Returns:
        True if `n_extra == 1`.
    """
    del fn
    return n_extra == 1


def _is_leaf_fn3(fn: LeafFn, n_extra: int) -> TypeGuard[LeafFn3]:
    """Narrow `fn` to `LeafFn3` when `n_extra == 2`.

    Args:
        fn: Leaf transformation callable.
        n_extra: Number of extra leaf arguments beyond the first.

    Returns:
        True if `n_extra == 2`.
    """
    del fn
    return n_extra == 2


def _is_leaf_fn4(fn: LeafFn, n_extra: int) -> TypeGuard[LeafFn4]:
    """Narrow `fn` to `LeafFn4` when `n_extra == 3`.

    Args:
        fn: Leaf transformation callable.
        n_extra: Number of extra leaf arguments beyond the first.

    Returns:
        True if `n_extra == 3`.
    """
    del fn
    return n_extra == 3


def _unwrap_leaf(leaf: TensorLeaf) -> TensorLeaf:
    """Unwrap a `VariableLeafProtocol` leaf to its inner `Tensor` value if applicable.

    Args:
        leaf: Input leaf value.

    Returns:
        Unwrapped `Tensor` if `leaf` is a `VariableLeafProtocol`, otherwise `leaf`.
    """
    if isinstance(leaf, VariableLeafProtocol):
        return asarray(leaf.value)
    return leaf


def _replace_variable_leaf(
    leaf: VariableLeafProtocol,
    new_val: PyTree,
) -> VariableLeafProtocol:
    """Create a new `VariableLeafProtocol` container of the same type holding `new_val`.

    Uses `leaf.replace(...)` on `MetadataVariableLeafProtocol` instances to preserve
    variable metadata (`tag`, `role`, `lora_rank`, etc.) and wraps `Tensor` values in
    `zero_jax.numpy.ndarray` (`JaxArray`) when the original variable leaf held a `JaxArray`.

    Args:
        leaf: Original variable leaf container (`Param`, `BatchStat`, `LoRAParam`).
        new_val: Replacement tensor or leaf value.

    Returns:
        New variable container of the same class wrapping `new_val`.
    """
    wrapped_val: PyTree = (
        JaxArray(new_val)
        if isinstance(new_val, Tensor) and isinstance(leaf.value, JaxArray)
        else new_val
    )
    if isinstance(leaf, MetadataVariableLeafProtocol) and isinstance(
        wrapped_val, (JaxArray, Tensor, int, float, bool, type(None))
    ):
        replaced_leaf: VariableLeafProtocol = leaf.replace(wrapped_val)
        return replaced_leaf
    cls_type = type(leaf)
    return cls_type(wrapped_val)


def _coerce_pytree_child(child: CustomMappingChild | MaskTree | ArrayLike) -> PyTree:
    """Narrow a child extracted from a `CustomMappingPyTreeProtocol` or `MappableDataclassProtocol` into a `PyTree`.

    Args:
        child: Child node extracted from a custom mapping or mappable dataclass.

    Returns:
        Validated `PyTree` node.
    """
    if isinstance(
        child,
        (
            Tensor,
            JaxArray,
            float,
            int,
            bool,
            type(None),
            MaskedNode,
            SerializedTensorLeaf,
            ArrayLikeProtocol,
            ToListArrayProtocol,
            ShapeDtypeProtocol,
            VariableLeafProtocol,
            CustomMappingPyTreeProtocol,
            MappableDataclassProtocol,
        ),
    ) and not isinstance(child, dict):
        return child
    if isinstance(child, Mapping):
        return {str(k): _coerce_pytree_child(v) for k, v in child.items()}
    if isinstance(child, tuple):
        return tuple(_coerce_pytree_child(item) for item in child)
    if isinstance(child, list):
        return [_coerce_pytree_child(item) for item in child]
    return None


def _apply_leaf_fn(
    fn: LeafFn,
    first: TensorLeaf,
    rest_leaves: Sequence[TensorLeaf],
) -> TensorLeaf:
    """Dispatch `fn` with the exact arity matching `1 + len(rest_leaves)`.

    Args:
        fn: Leaf transformation callable taking 1 to 4 arguments.
        first: Primary leaf value.
        rest_leaves: Additional leaf values from co-traversed PyTrees.

    Returns:
        Transformed `TensorLeaf` value.

    Raises:
        ValueError: If `len(rest_leaves) > 3`.
    """
    u_first = _unwrap_leaf(first)
    u_rest = [_unwrap_leaf(r) for r in rest_leaves]
    if isinstance(u_first, MaskedNode) or any(
        isinstance(r, MaskedNode) for r in u_rest
    ):
        return MaskedNode()
    n_extra = len(u_rest)
    if _is_leaf_fn1(fn, n_extra):
        res = fn(u_first)
    elif _is_leaf_fn2(fn, n_extra):
        res = fn(u_first, u_rest[0])
    elif _is_leaf_fn3(fn, n_extra):
        res = fn(u_first, u_rest[0], u_rest[1])
    elif _is_leaf_fn4(fn, n_extra):
        res = fn(u_first, u_rest[0], u_rest[1], u_rest[2])
    else:
        raise ValueError(
            f"tree_map supports between 1 and 4 PyTrees, got {1 + n_extra}."
        )
    if (
        isinstance(first, VariableLeafProtocol)
        and res is not None
        and not isinstance(res, (VariableLeafProtocol, MaskedNode))
    ):
        return _replace_variable_leaf(first, res)
    if isinstance(first, JaxArray) and isinstance(res, Tensor):
        return JaxArray.from_compiler_tensor(res)
    return res


def _rebuild_mapping(
    template: Mapping[str, PyTree] | CustomMappingPyTreeProtocol,
    result_dict: dict[str, PyTree],
) -> PyTree:
    """Reconstruct a mapping container matching `template` (`dict`, `State`, or `FrozenDict`).

    Args:
        template: Original mapping or custom mapping container.
        result_dict: Mapped key-value dictionary.

    Returns:
        Reconstructed mapping container of the same type as `template`.
    """
    if (
        isinstance(template, CustomMappingPyTreeProtocol)
        and type(template).__name__ != "dict"
    ):
        cls_type = type(template)
        return cls_type(result_dict)
    return result_dict


def _rebuild_sequence(
    template: tuple[PyTree, ...] | list[PyTree],
    items: list[PyTree],
) -> PyTree:
    """Reconstruct a list, tuple, or NamedTuple matching `template`'s container type.

    Args:
        template: Original sequence container (`list`, `tuple`, or `NamedTuple`).
        items: Mapped child elements.

    Returns:
        Reconstructed sequence or `NamedTuple` instance.
    """
    if isinstance(template, list):
        return list(items)
    if isinstance(template, NamedTupleProtocol):
        return template._make(items)
    return tuple(items)


def _extract_rest_seqs(
    tree_len: int,
    rest: Sequence[PyTree],
) -> list[tuple[PyTree, ...] | list[PyTree]]:
    """Validate that all `rest` items are sequences of length `tree_len`.

    Args:
        tree_len: Expected sequence length.
        rest: Co-traversed PyTree sequences.

    Returns:
        List of validated sequence containers from `rest`.

    Raises:
        ValueError: If any element in `rest` is not a tuple/list of length `tree_len`.
    """
    rest_seqs: list[tuple[PyTree, ...] | list[PyTree]] = []
    for r in rest:
        if not isinstance(r, (tuple, list)) or len(r) != tree_len:
            raise ValueError(
                "PyTree structure mismatch: expected sequence of matching length."
            )
        rest_seqs.append(r)
    return rest_seqs


def _extract_leaf(node: PyTree) -> TensorLeaf:
    """Validate that `node` is a leaf and return it as a `TensorLeaf`.

    Args:
        node: Co-traversed PyTree node expected to be a leaf.

    Returns:
        The leaf value.

    Raises:
        ValueError: If `node` is a Mapping, custom mapping, dataclass, tuple, or list container.
    """
    if not isinstance(node, MaskedNode) and isinstance(
        node,
        (
            MappableDataclassProtocol,
            CustomMappingPyTreeProtocol,
            Mapping,
            tuple,
            list,
        ),
    ):
        raise ValueError(
            "PyTree structure mismatch: expected leaf node across all trees."
        )
    return node


def _is_optax_leaf(node: JaxArrayLikeSpec | PyTree) -> bool:
    """Check whether `node` should be treated as an atomic PyTree leaf in `zero_jax.tree_util`.

    Args:
        node: Candidate PyTree node.

    Returns:
        True if `node` is `None`, `MaskedNode`, or `VariableLeafProtocol`.
    """
    return node is None or isinstance(node, (MaskedNode, VariableLeafProtocol))


def tree_map(
    fn: LeafFn,
    tree: PyTree,
    *rest: PyTree,
) -> PyTree:
    """Apply a function to every leaf across one or more PyTrees with matching structure.

    Delegates structural flattening to `zero_jax.tree_util` while preserving
    `MaskedNode`, `zero_flax.nnx.Variable`, `zero_flax.nnx.State`, and `FrozenDict`
    container and leaf semantics.

    Args:
        fn: Callable taking 1 to 4 leaves (one per input tree) and returning a transformed leaf.
        tree: Primary PyTree structure.
        *rest: Additional PyTrees with identical container structure (up to 3 extra trees).

    Returns:
        New PyTree with the same structure as `tree` and transformed leaves.

    Raises:
        ValueError: If any PyTree in `rest` has a structure or length mismatch with `tree`,
            or if more than 4 PyTrees are passed.
    """
    return _tree_map_impl(fn, tree, rest)


def _tree_map_impl(
    fn: LeafFn,
    tree: PyTree,
    rest: Sequence[PyTree],
) -> PyTree:
    """Recursively traverse `tree` and `rest` and apply `fn` at the leaves.

    Args:
        fn: Leaf transformation callable taking `1 + len(rest)` arguments.
        tree: Primary PyTree node.
        rest: Sequence of co-traversed PyTree nodes.

    Returns:
        Transformed PyTree node matching `tree`.

    Raises:
        ValueError: If container structures or lengths do not match across `tree` and `rest`.
    """
    if isinstance(tree, MappableDataclassProtocol):
        field_names = tree.chex_mappable_fields()
        field_values = [_coerce_pytree_child(v) for v in tree.chex_field_values()]
        primary_fields = dict(zip(field_names, field_values))
        rest_field_maps: list[dict[str, PyTree]] = []
        for r in rest:
            if (
                isinstance(r, MappableDataclassProtocol)
                and r.chex_mappable_fields() == field_names
            ):
                r_vals = [_coerce_pytree_child(v) for v in r.chex_field_values()]
                rest_field_maps.append(dict(zip(r.chex_mappable_fields(), r_vals)))
            else:
                raise ValueError(
                    "PyTree structure mismatch: expected MappableDataclass with matching fields."
                )
        dc_result: dict[str, PyTree] = {}
        for k in field_names:
            other_vals = [rm[k] for rm in rest_field_maps]
            dc_result[k] = _tree_map_impl(fn, primary_fields[k], other_vals)
        dc_cls = type(tree)
        return dc_cls(**dc_result)
    if isinstance(tree, (Mapping, CustomMappingPyTreeProtocol)):
        result_dict: dict[str, PyTree] = {}
        tree_keys = set(tree.keys())
        rest_maps: list[Mapping[str, PyTree] | CustomMappingPyTreeProtocol] = []
        for r in rest:
            if (
                not isinstance(r, (Mapping, CustomMappingPyTreeProtocol))
                or set(r.keys()) != tree_keys
            ):
                raise ValueError(
                    "PyTree structure mismatch: expected Mapping with matching keys."
                )
            rest_maps.append(r)
        for k in tree:
            other_vals = [_coerce_pytree_child(rm[k]) for rm in rest_maps]
            result_dict[k] = _tree_map_impl(
                fn, _coerce_pytree_child(tree[k]), other_vals
            )
        return _rebuild_mapping(tree, result_dict)
    if isinstance(tree, MaskedNode):
        leaf_rest_m: list[TensorLeaf] = [_extract_leaf(r) for r in rest]
        return _apply_leaf_fn(fn, tree, leaf_rest_m)
    if isinstance(tree, (tuple, list)):
        seq_items: list[PyTree] = []
        rest_seqs = _extract_rest_seqs(len(tree), rest)
        for idx, item in enumerate(tree):
            other_items: list[PyTree] = [r_seq[idx] for r_seq in rest_seqs]
            seq_items.append(_tree_map_impl(fn, item, other_items))
        return _rebuild_sequence(tree, seq_items)
    leaf_rest: list[TensorLeaf] = [_extract_leaf(r) for r in rest]
    return _apply_leaf_fn(fn, tree, leaf_rest)


def tree_leaves(tree: PyTree) -> list[TensorLeaf]:
    """Collect all leaf values from a PyTree in depth-first order using `zero_jax.tree_util`.

    Args:
        tree: Input PyTree structure.

    Returns:
        Flat list of `TensorLeaf` values (excluding `MaskedNode`).
    """
    if isinstance(tree, MappableDataclassProtocol):
        dc_leaves: list[TensorLeaf] = []
        for fval in tree.chex_field_values():
            dc_leaves.extend(tree_leaves(_coerce_pytree_child(fval)))
        return dc_leaves
    if isinstance(tree, (Mapping, CustomMappingPyTreeProtocol)):
        map_leaves: list[TensorLeaf] = []
        for k in tree:
            map_leaves.extend(tree_leaves(_coerce_pytree_child(tree[k])))
        return map_leaves
    if isinstance(tree, (tuple, list)) and not isinstance(tree, MaskedNode):
        seq_leaves: list[TensorLeaf] = []
        for item in tree:
            seq_leaves.extend(tree_leaves(item))
        return seq_leaves
    if isinstance(tree, MaskedNode):
        return []
    return [tree]


def tree_zeros_like(tree: Params, dtype: DTypeLike = None) -> Updates:
    """Create an identical PyTree structure where every leaf is a zero Tensor.

    Args:
        tree: Input parameter PyTree.
        dtype: Optional override data type for zero tensors.

    Returns:
        Zero-initialized PyTree matching `tree`.
    """

    def _zero_leaf(x: TensorLeaf) -> TensorLeaf:
        """Create a zero Tensor matching leaf `x`.

        Args:
            x: Leaf value from parameter PyTree.

        Returns:
            Zero Tensor matching `x`.
        """
        if x is None or isinstance(x, MaskedNode):
            return x
        return zeros_like(x, dtype=dtype)

    return tree_map(_zero_leaf, tree)


def tree_ones_like(tree: Params, dtype: DTypeLike = None) -> Updates:
    """Create an identical PyTree structure where every leaf is a ones Tensor.

    Args:
        tree: Input parameter PyTree.
        dtype: Optional override data type for ones tensors.

    Returns:
        Ones-initialized PyTree matching `tree`.
    """

    def _one_leaf(x: TensorLeaf) -> TensorLeaf:
        """Create a ones Tensor matching leaf `x`.

        Args:
            x: Leaf value from parameter PyTree.

        Returns:
            Ones Tensor matching `x`.
        """
        if x is None or isinstance(x, MaskedNode):
            return x
        return ones_like(x, dtype=dtype)

    return tree_map(_one_leaf, tree)


def tree_add(first: PyTree, *rest: PyTree) -> PyTree:
    """Add two or more PyTrees element-wise across corresponding leaves.

    Args:
        first: First PyTree.
        *rest: Additional PyTrees to add to `first`.

    Returns:
        Element-wise sum PyTree.
    """
    acc = first
    for other in rest:
        acc = tree_map(
            lambda x, y: None if x is None or y is None else asarray(x) + asarray(y),
            acc,
            other,
        )
    return acc


def tree_sub(first: PyTree, second: PyTree) -> PyTree:
    """Subtract `second` from `first` element-wise across corresponding leaves.

    Args:
        first: Minuend PyTree.
        second: Subtrahend PyTree.

    Returns:
        Element-wise difference PyTree `first - second`.
    """
    return tree_map(
        lambda x, y: None if x is None or y is None else asarray(x) - asarray(y),
        first,
        second,
    )


def tree_mul(first: PyTree, second: PyTree) -> PyTree:
    """Multiply two PyTrees element-wise across corresponding leaves.

    Args:
        first: First PyTree.
        second: Second PyTree.

    Returns:
        Element-wise product PyTree `first * second`.
    """
    return tree_map(
        lambda x, y: None if x is None or y is None else asarray(x) * asarray(y),
        first,
        second,
    )


def tree_scale(scalar: Scalar | ArrayLike, tree: PyTree) -> PyTree:
    """Multiply every leaf in `tree` by `scalar`.

    Args:
        scalar: Scalar factor (Python float/int or scalar Tensor/JaxArray).
        tree: Input PyTree to scale.

    Returns:
        Scaled PyTree.
    """
    s_t = asarray(scalar)
    return tree_map(lambda x: None if x is None else s_t * asarray(x), tree)


def tree_vdot(first: PyTree, second: PyTree) -> Tensor:
    """Compute the inner (dot) product between two PyTrees of tensors.

    Args:
        first: First PyTree.
        second: Second PyTree with identical structure.

    Returns:
        Scalar Tensor holding the sum of element-wise products across all leaves.
    """
    prod_tree = tree_mul(first, second)
    total: Tensor = asarray(0.0)
    for leaf in tree_leaves(prod_tree):
        unwrapped = _unwrap_leaf(leaf)
        if unwrapped is not None and not isinstance(unwrapped, MaskedNode):
            total = total + reduce_sum(asarray(unwrapped))
    return total


def tree_l2_norm(tree: PyTree, squared: bool = False) -> Tensor:
    """Compute the global L2 norm across all leaves in a PyTree.

    Args:
        tree: Input PyTree of tensors or scalars.
        squared: If True, return the sum of squared elements without taking the square root.

    Returns:
        Scalar Tensor holding the L2 norm (or squared L2 norm).
    """
    leaves = tree_leaves(tree)
    total_sq: Tensor = asarray(0.0)
    for leaf in leaves:
        unwrapped = _unwrap_leaf(leaf)
        if unwrapped is not None and not isinstance(unwrapped, MaskedNode):
            t = asarray(unwrapped)
            total_sq = total_sq + reduce_sum(t * t)
    if squared:
        return total_sq
    return sqrt(total_sq)


def leaf_l2_norm(x: TensorLeaf) -> Tensor:
    """Compute the L2 norm of a single leaf tensor.

    Args:
        x: Input leaf tensor or scalar.

    Returns:
        Scalar Tensor holding the L2 norm of `x`.
    """
    unwrapped = _unwrap_leaf(x)
    if unwrapped is None or isinstance(unwrapped, MaskedNode):
        return asarray(0.0)
    t = asarray(unwrapped)
    return sqrt(reduce_sum(t * t))


def evaluate_schedule(
    lr_or_schedule: ScalarOrSchedule, count: Tensor | int
) -> float | Tensor:
    """Evaluate a learning rate or weight decay scalar/schedule at step `count`.

    Args:
        lr_or_schedule: Scalar float/int/Tensor or callable schedule function.
        count: Current integer or Tensor step count.

    Returns:
        Evaluated scalar or Tensor step value.
    """
    if callable(lr_or_schedule):
        return lr_or_schedule(count)
    return lr_or_schedule


def _is_filter_spec(
    obj: MaskOrFn | PyTree,
) -> TypeGuard[FilterSpec]:
    """Check whether `obj` is a structural `FilterPredicateProtocol` or variable leaf class.

    Args:
        obj: Candidate mask specification.

    Returns:
        True if `obj` is a structural filter object or variable class.
    """
    return is_filter_spec_object(obj)


def evaluate_filter_mask_tree(
    filter_spec: FilterSpec | FilterCallable,
    params: Params,
    prefix: tuple[str, ...] = (),
) -> MaskTree:
    """Evaluate a structural filter predicate across `params` to build a boolean `MaskTree`.

    Args:
        filter_spec: `FilterPredicateProtocol` instance, variable class, or `(path, value) -> bool` callable.
        params: Target parameters PyTree.
        prefix: Current tuple of string path segments from the root.

    Returns:
        Boolean `MaskTree` matching the container structure of `params`.
    """
    predicate = to_filter_predicate(filter_spec)
    if isinstance(params, MappableDataclassProtocol):
        return tuple(
            evaluate_filter_mask_tree(
                predicate,
                _coerce_pytree_child(val),
                (*prefix, fname),
            )
            for fname, val in zip(
                params.chex_mappable_fields(),
                params.chex_field_values(),
            )
        )
    if isinstance(params, (Mapping, CustomMappingPyTreeProtocol)):
        return {
            str(k): evaluate_filter_mask_tree(
                predicate,
                _coerce_pytree_child(params[k]),
                (*prefix, str(k)),
            )
            for k in params
        }
    if isinstance(params, tuple):
        return tuple(
            evaluate_filter_mask_tree(predicate, item, (*prefix, str(idx)))
            for idx, item in enumerate(params)
        )
    if isinstance(params, list):
        return [
            evaluate_filter_mask_tree(predicate, item, (*prefix, str(idx)))
            for idx, item in enumerate(params)
        ]
    return bool(predicate(prefix, params))


def resolve_mask(mask: MaskOrFn, params: Params) -> MaskTree | None:
    """Resolve an optional mask, structural filter predicate, or mask callable against `params`.

    Args:
        mask: Boolean mask PyTree, `FilterPredicateProtocol` / variable class,
            callable `(Params) -> MaskTree`, or None.
        params: Current model parameters PyTree.

    Returns:
        Resolved `MaskTree` or None.
    """
    if mask is None:
        return None
    if _is_filter_spec(mask):
        return evaluate_filter_mask_tree(mask, params)
    if is_mask_fn(mask):
        resolved = mask(params)
        if _is_filter_spec(resolved):
            return evaluate_filter_mask_tree(resolved, params)
        return resolved
    return mask


def _coerce_submask(val: PyTree | MaskTree) -> MaskTree:
    """Coerce a child mask node extracted from a custom mapping into a `MaskTree`.

    Args:
        val: Extracted child mask node.

    Returns:
        Validated `MaskTree`.
    """
    if not isinstance(val, type) and isinstance(
        val, (bool, FilterPredicateProtocol, VariableLeafProtocol)
    ):
        return val
    if is_filter_spec_object(val):
        return val
    if isinstance(val, tuple):
        return tuple(_coerce_submask(item) for item in val)
    if isinstance(val, list):
        return [_coerce_submask(item) for item in val]
    if isinstance(val, (Mapping, CustomMappingPyTreeProtocol)):
        return {str(k): _coerce_submask(_coerce_pytree_child(val[k])) for k in val}
    return bool(val)


def apply_mask_tree(
    masked_tree: Updates,
    unmasked_tree: Updates,
    mask_tree: MaskTree,
) -> Updates:
    """Select leaves from `masked_tree` where `mask_tree` is True and `unmasked_tree` where False.

    Args:
        masked_tree: PyTree of updates with transformation applied.
        unmasked_tree: PyTree of fallback updates when masked out.
        mask_tree: Boolean, `Filter`, or nested structure of booleans matching the PyTree.

    Returns:
        Combined PyTree respecting the mask.
    """
    if _is_filter_spec(mask_tree):
        resolved_filter = evaluate_filter_mask_tree(mask_tree, unmasked_tree)
        return apply_mask_tree(masked_tree, unmasked_tree, resolved_filter)
    if isinstance(mask_tree, VariableLeafProtocol):
        return masked_tree if bool(mask_tree.value) else unmasked_tree
    if isinstance(mask_tree, bool):
        return masked_tree if mask_tree else unmasked_tree
    if (
        isinstance(mask_tree, (Mapping, CustomMappingPyTreeProtocol))
        and isinstance(masked_tree, (Mapping, CustomMappingPyTreeProtocol))
        and isinstance(unmasked_tree, (Mapping, CustomMappingPyTreeProtocol))
    ):
        mask_keys = set(mask_tree.keys())
        return _rebuild_mapping(
            masked_tree,
            {
                k: apply_mask_tree(
                    _coerce_pytree_child(masked_tree[k]),
                    _coerce_pytree_child(unmasked_tree[k]),
                    _coerce_submask(_coerce_pytree_child(mask_tree[k]))
                    if k in mask_keys
                    else True,
                )
                for k in masked_tree
            },
        )
    if (
        isinstance(mask_tree, tuple)
        and isinstance(masked_tree, tuple)
        and isinstance(unmasked_tree, tuple)
    ):
        return _rebuild_sequence(
            masked_tree,
            [
                apply_mask_tree(m_val, u_val, b_val)
                for m_val, u_val, b_val in zip(masked_tree, unmasked_tree, mask_tree)
            ],
        )
    if (
        isinstance(mask_tree, list)
        and isinstance(masked_tree, list)
        and isinstance(unmasked_tree, list)
    ):
        return [
            apply_mask_tree(m_val, u_val, b_val)
            for m_val, u_val, b_val in zip(masked_tree, unmasked_tree, mask_tree)
        ]
    raise ValueError(
        "Mask tree container structure does not match masked_tree and unmasked_tree."
    )


def safe_norm(
    x: ArrayLike,
    min_norm: float | ArrayLike,
    ord: int | float | str | None = None,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Compute the vector or matrix norm of `x` bounded below by `min_norm` with finite zero-point gradients.

    Args:
        x: Input tensor or array-like.
        min_norm: Minimum lower bound on the returned norm.
        ord: Optional norm order (`None`, `2`, `'fro'`, `1`, `inf`, `-inf`, or numeric `p`).
        axis: Axis or axes along which to compute the norm.
        keepdims: Whether to keep reduced dimensions as length 1.

    Returns:
        Tensor of safe norms bounded below by `min_norm`.
    """
    t = asarray(x)
    min_t = asarray(min_norm)

    def _raw_norm(val: Tensor, keep: bool) -> Tensor:
        """Compute unclipped norm of `val` for order `ord`.

        Args:
            val: Input tensor.
            keep: Whether to retain reduced dimensions.

        Returns:
            Computed norm Tensor.
        """
        if ord is None or ord == 2 or ord == "fro":
            return sqrt(reduce_sum(val * val, axis=axis, keepdims=keep))
        if ord == 1:
            return reduce_sum(abs_tensor(val), axis=axis, keepdims=keep)
        if ord == "inf" or (isinstance(ord, float) and ord == INF):
            return reduce_max(abs_tensor(val), axis=axis, keepdims=keep)
        if ord == "-inf" or (isinstance(ord, float) and ord == NEG_INF):
            return reduce_min(abs_tensor(val), axis=axis, keepdims=keep)
        p_ord = float(ord)
        return power(
            reduce_sum(power(abs_tensor(val), p_ord), axis=axis, keepdims=keep),
            1.0 / p_ord,
        )

    norm_kd = _raw_norm(t, True)
    masked_x = where(norm_kd <= min_t, ones_like(t), t)
    norm_squeezed = norm_kd if keepdims else squeeze_axes(norm_kd, axis)
    masked_norm = _raw_norm(masked_x, keepdims)
    return where(norm_squeezed <= min_t, min_t, masked_norm)


def safe_root_mean_squares(
    x: ArrayLike,
    min_rms: float | ArrayLike,
) -> Tensor:
    """Compute `maximum(sqrt(mean(x ** 2)), min_rms)` with finite gradients at `0.0`.

    Args:
        x: Input tensor or array-like.
        min_rms: Minimum lower bound on the returned root-mean-square.

    Returns:
        Scalar Tensor holding the safe root-mean-square value.
    """
    t = asarray(x)
    min_t = asarray(min_rms)
    rms = sqrt(reduce_mean(t * t))
    masked_x = where(rms <= min_t, ones_like(t), t)
    return where(rms <= min_t, min_t, sqrt(reduce_mean(masked_x * masked_x)))


_DTYPE_MAX_LIMITS: dict[str, int | float] = {
    "int8": 127,
    "int16": 32767,
    "int32": 2147483647,
    "int64": 9223372036854775807,
    "uint8": 255,
    "uint16": 65535,
    "uint32": 4294967295,
    "uint64": 18446744073709551615,
    "float16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
    "float32": 3.4028234663852886e38,
    "float64": 1.7976931348623157e308,
}


def safe_increment(count: ArrayLike) -> Tensor:
    """Increment `count` by `1` while saturating at the maximum value of `count`'s dtype.

    Args:
        count: Integer or floating-point step counter scalar or tensor.

    Returns:
        Incremented counter Tensor saturated at the dtype maximum.

    Raises:
        ValueError: If `count` has a non-numeric (e.g. boolean) dtype.
    """
    c_t = (
        asarray(count, dtype="int32")
        if isinstance(count, int) and not isinstance(count, bool)
        else asarray(count)
    )
    dt_name = c_t.dtype.value
    if dt_name not in _DTYPE_MAX_LIMITS:
        raise ValueError(
            f"Cannot safely increment count with dtype {dt_name}; expected integer or floating dtype."
        )
    max_bound = _DTYPE_MAX_LIMITS[dt_name]
    if dt_name in ("int64", "uint64") and not (
        isinstance(c_t.data, ProxyTensor) or _tracer.is_tracing
    ):
        raw_scalar = (
            c_t.data.tolist() if isinstance(c_t.data, ArrayLikeProtocol) else c_t.item()
        )
        cur_int = int(raw_scalar) if isinstance(raw_scalar, (int, float)) else 0
        inc_int = cur_int + 1 if cur_int < int(max_bound) else int(max_bound)
        return asarray(inc_int, dtype=dt_name)
    max_t = asarray(max_bound, dtype=dt_name)
    one_t = asarray(1, dtype=dt_name)
    return asarray(where(c_t < max_t, c_t + one_t, max_t), dtype=dt_name)


safe_int32_increment = safe_increment


def logsumexp(
    x: ArrayLike,
    axis: int | tuple[int, ...] | None = -1,
    keepdims: bool = False,
) -> Tensor:
    """Compute numerically stable log(sum(exp(x))) along `axis`.

    Args:
        x: Input log-potentials tensor.
        axis: Axis or axes to reduce over.
        keepdims: Whether to retain reduced dimensions.

    Returns:
        Numerically stable log-sum-exp Tensor.
    """
    t = asarray(x)
    if isinstance(t.data, ProxyTensor) or _tracer.is_tracing:
        sum_exp_traced = reduce_sum(exp(t), axis=axis, keepdims=keepdims)
        return log(maximum(sum_exp_traced, 1e-30))
    c = reduce_max(t, axis=axis, keepdims=True)
    c_safe = where(abs_val(c) == INF, 0.0, c)
    shifted = where(abs_val(t) == INF, NEG_INF, t - c_safe)
    sum_exp = reduce_sum(exp(shifted), axis=axis, keepdims=keepdims)
    c_out = c_safe if keepdims else squeeze_axes(c_safe, axis)
    return c_out + log(where(sum_exp == 0.0, 1.0, sum_exp))


def log_softmax(
    logits: ArrayLike,
    axis: int | tuple[int, ...] | None = -1,
    where_mask: ArrayLike | None = None,
) -> Tensor:
    """Compute numerically stable log-softmax along `axis` handling `-inf` and optional mask.

    Args:
        logits: Unnormalized log probabilities.
        axis: Axis or axes along which the log-softmax is computed.
        where_mask: Optional boolean mask indicating valid elements to include.

    Returns:
        Log-probabilities Tensor matching the shape of `logits`.
    """
    l_arr = asarray(logits)
    if (
        isinstance(l_arr.data, ProxyTensor) or _tracer.is_tracing
    ) and where_mask is None:
        sum_exp_traced = reduce_sum(exp(l_arr), axis=axis, keepdims=True)
        return l_arr - log(maximum(sum_exp_traced, 1e-30))
    if where_mask is not None:
        w_arr = asarray(where_mask)
        l_arr = where(w_arr, l_arr, NEG_INF)
    c = reduce_max(l_arr, axis=axis, keepdims=True)
    c_safe = where(abs_val(c) == INF, 0.0, c)
    l_minus_c = where(abs_val(l_arr) == INF, NEG_INF, l_arr - c_safe)
    exp_l_c = exp(l_minus_c)
    if where_mask is not None:
        exp_l_c = where(asarray(where_mask), exp_l_c, 0.0)
    sumexp = reduce_sum(exp_l_c, axis=axis, keepdims=True)
    logsumexp_val = log(where(sumexp == 0.0, 1.0, sumexp))
    out = where(
        abs_val(l_arr) == INF,
        NEG_INF,
        l_minus_c - logsumexp_val,
    )
    if where_mask is not None:
        return where(asarray(where_mask), out, 0.0)
    return out


def softmax(
    logits: ArrayLike,
    axis: int | tuple[int, ...] | None = -1,
    where_mask: ArrayLike | None = None,
) -> Tensor:
    """Compute numerically stable softmax probabilities along `axis` with optional mask.

    Args:
        logits: Unnormalized log probabilities.
        axis: Axis or axes along which the softmax is computed.
        where_mask: Optional boolean mask indicating valid elements to include.

    Returns:
        Normalized probability distribution Tensor along `axis`.
    """
    probs = exp(log_softmax(logits, axis=axis, where_mask=where_mask))
    if where_mask is not None:
        return where(asarray(where_mask), probs, 0.0)
    return probs


def squeeze_axes(x: Tensor, axis: int | tuple[int, ...] | None) -> Tensor:
    """Remove specified singleton axes from a tensor after a `keepdims=True` reduction.

    Args:
        x: Tensor with singleton dimensions at `axis`.
        axis: Axis or axes to remove, or None to squeeze all dimensions to a scalar.

    Returns:
        Reshaped Tensor with the target axes removed.
    """
    if axis is None:
        return reshape(x, ())
    ndim = x.ndim
    axes = (axis,) if isinstance(axis, int) else axis
    norm_axes = {a if a >= 0 else ndim + a for a in axes}
    new_shape = [dim for i, dim in enumerate(concrete_shape(x)) if i not in norm_axes]
    return reshape(x, new_shape)


__all__ = [
    "INF",
    "NEG_INF",
    "abs_tensor",
    "abs_val",
    "apply_mask_tree",
    "arange",
    "asarray",
    "clip",
    "concatenate",
    "concrete_dim",
    "concrete_shape",
    "cos",
    "evaluate_filter_mask_tree",
    "evaluate_schedule",
    "exp",
    "expand_dims",
    "floor",
    "full_like",
    "leaf_l2_norm",
    "log",
    "log1p",
    "log_softmax",
    "logsumexp",
    "maximum",
    "mean_axis",
    "minimum",
    "ones",
    "ones_like",
    "power",
    "reduce_max",
    "reduce_mean",
    "reduce_min",
    "reduce_sum",
    "reshape",
    "resolve_mask",
    "safe_increment",
    "safe_int32_increment",
    "safe_norm",
    "safe_root_mean_squares",
    "sigmoid",
    "sign",
    "sin",
    "softmax",
    "sqrt",
    "squeeze",
    "squeeze_axes",
    "stack",
    "sum_to_Float",
    "take_along_axis",
    "tree_add",
    "tree_l2_norm",
    "tree_leaves",
    "tree_map",
    "tree_mul",
    "tree_ones_like",
    "tree_scale",
    "tree_sub",
    "tree_vdot",
    "tree_zeros_like",
    "where",
    "zeros",
    "zeros_like",
]
