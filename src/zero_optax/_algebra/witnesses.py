"""Explicit typeclass witnesses, monoidal PyTree folds, codecs, and ProvenGraph IR verification for zero-optax."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TypeVar

from ml_switcheroo_ir import (
    ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    FrozenLogicalGraph,
    LogicalGraph,
    ProvenGraph,
    freeze_graph,
    prove_acyclic_sorted,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)
from ml_switcheroo_types import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    FLOAT_EQ,
    FLOAT_HASH,
    FLOAT_ORD,
    AcyclicAndSchemaPhase,
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    Codec,
    CodecError,
    Eq,
    Err,
    GraphCycleDiagnosticError,
    HashableWitness,
    Invalid,
    Monoid,
    NodeId,
    Ok,
    Ord,
    Pretty,
    Result,
    SchemaValidationBatchError,
    Semigroup,
    ShardingValidationBatchError,
    tuple_eq,
    tuple_monoid,
    tuple_ord,
)

from zero_optax._algebra.errors import IrUpstreamDomainFault, ZeroOptaxDomainError
from zero_optax._types import (
    MaskedNode,
    NestedScalarList,
    SerializedTensorLeaf,
    StateDictTree,
)

_T = TypeVar("_T")
_M = TypeVar("_M")

FLOAT_SUM_MONOID: Monoid[float] = Monoid(
    empty=lambda: 0.0,
    semigroup=Semigroup(combine=lambda lhs, rhs: lhs + rhs),
)

DIAGNOSTIC_TUPLE_MONOID: Monoid[tuple[str, ...]] = tuple_monoid()

MASKED_NODE_EQ: Eq[MaskedNode] = Eq(eq=lambda lhs, rhs: lhs == rhs)
MASKED_NODE_HASH: HashableWitness[MaskedNode] = HashableWitness(
    eq_witness=MASKED_NODE_EQ,
    hash_value=hash,
)
MASKED_NODE_PRETTY: Pretty[MaskedNode] = Pretty(
    render=lambda node: node.orbax_state_type()
)

SERIALIZED_TENSOR_LEAF_EQ: Eq[SerializedTensorLeaf] = Eq(
    eq=lambda lhs, rhs: (
        lhs.shape == rhs.shape and lhs.dtype == rhs.dtype and lhs.data == rhs.data
    )
)
SERIALIZED_TENSOR_LEAF_PRETTY: Pretty[SerializedTensorLeaf] = Pretty(render=repr)


def build_transformation_monoid(
    empty_tx: Callable[[], _T],
    chain_tx: Callable[[_T, _T], _T],
) -> Monoid[_T]:
    """Construct a `Monoid[_T]` witness over gradient transformations (`identity` unit + `chain` combine).

    Args:
        empty_tx: Nullary constructor returning the identity gradient transformation.
        chain_tx: Binary associative composition chaining two gradient transformations.

    Returns:
        `Monoid[_T]` algebraic dictionary over gradient transformations.
    """
    return Monoid(empty=empty_tx, semigroup=Semigroup(combine=chain_tx))


def _is_nested_scalar_list(val: StateDictTree) -> bool:
    """Validate whether a `StateDictTree` value is a legal `NestedScalarList` tensor payload.

    Args:
        val: Candidate `StateDictTree` element.

    Returns:
        True if `val` consists solely of `int`, `float`, `bool`, or nested `list` containers thereof.
    """
    if isinstance(val, (int, float, bool)):
        return True
    if isinstance(val, list):
        return all(_is_nested_scalar_list(item) for item in val)
    return False


def _coerce_nested_scalar_list(val: StateDictTree) -> NestedScalarList:
    """Convert a validated `StateDictTree` into a `NestedScalarList`.

    Args:
        val: Validated `StateDictTree` payload (`int`, `float`, `bool`, or `list`).

    Returns:
        Typed `NestedScalarList` value.
    """
    if isinstance(val, (int, float, bool)):
        return val
    if isinstance(val, list):
        return [_coerce_nested_scalar_list(item) for item in val]
    return 0.0


def _encode_serialized_tensor_leaf(
    leaf: SerializedTensorLeaf,
) -> dict[str, StateDictTree]:
    """Encode a `SerializedTensorLeaf` into a wire dictionary of `StateDictTree` values.

    Args:
        leaf: Immutable `SerializedTensorLeaf` instance.

    Returns:
        Wire dictionary with `'data'`, `'dtype'`, and `'shape'` entries.
    """
    data_tree: StateDictTree = _nested_scalar_to_state_dict(leaf.data)
    shape_tree: list[StateDictTree] = [int(d) for d in leaf.shape]
    return {
        "data": data_tree,
        "dtype": leaf.dtype,
        "shape": shape_tree,
    }


def _nested_scalar_to_state_dict(data: NestedScalarList) -> StateDictTree:
    """Widen a `NestedScalarList` payload into a `StateDictTree`.

    Args:
        data: Nested scalar list or scalar value.

    Returns:
        Equivalent `StateDictTree` structure.
    """
    if isinstance(data, list):
        return [_nested_scalar_to_state_dict(item) for item in data]
    return data


def _decode_serialized_tensor_leaf(
    wire: Mapping[str, StateDictTree],
) -> Result[CodecError, SerializedTensorLeaf]:
    """Decode a wire mapping into a validated `SerializedTensorLeaf`.

    Args:
        wire: Candidate wire dictionary containing `'data'`, `'shape'`, and `'dtype'`.

    Returns:
        `Ok(SerializedTensorLeaf)` on valid wire payloads, or `Err(CodecError)`.
    """
    raw_dtype = wire.get("dtype")
    if not isinstance(raw_dtype, str) or not raw_dtype:
        return Err(
            CodecError(
                path=("dtype",),
                expected="non-empty dtype string",
                actual_description=repr(raw_dtype),
                message="SerializedTensorLeaf wire payload missing non-empty 'dtype' string.",
            )
        )
    raw_shape = wire.get("shape")
    if not isinstance(raw_shape, (list, tuple)) or not all(
        isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in raw_shape
    ):
        return Err(
            CodecError(
                path=("shape",),
                expected="sequence of non-negative ints",
                actual_description=repr(raw_shape),
                message="SerializedTensorLeaf wire payload has invalid 'shape'.",
            )
        )
    if "data" not in wire or not _is_nested_scalar_list(wire["data"]):
        return Err(
            CodecError(
                path=("data",),
                expected="scalar or nested list of numeric scalars",
                actual_description=repr(wire.get("data")),
                message="SerializedTensorLeaf wire payload has invalid 'data'.",
            )
        )
    shape_tuple = tuple(int(d) for d in raw_shape if isinstance(d, int))
    return Ok(
        SerializedTensorLeaf(
            data=_coerce_nested_scalar_list(wire["data"]),
            shape=shape_tuple,
            dtype=raw_dtype,
        )
    )


SERIALIZED_LEAF_CODEC: Codec[dict[str, StateDictTree], SerializedTensorLeaf] = Codec(
    encode=_encode_serialized_tensor_leaf,
    decode=_decode_serialized_tensor_leaf,
)


def pytree_fold_map(
    leaves: Sequence[_T],
    monoid: Monoid[_M],
    project: Callable[[_T], _M],
) -> _M:
    """Fold a sequence of flattened PyTree leaves through a `Monoid[_M]` witness.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        monoid: Target `Monoid[_M]` algebraic dictionary.
        project: Projection mapping each leaf `_T` into `_M`.

    Returns:
        Accumulated monoidal value across all leaves (`monoid.empty()` when `leaves` is empty).
    """
    return monoid.mconcat(project(leaf) for leaf in leaves)


def pytree_leaves_all(
    leaves: Sequence[_T],
    predicate: Callable[[_T], bool],
) -> bool:
    """Evaluate universal quantification across `leaves` via `BOOL_ALL_MONOID`.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        predicate: Boolean predicate evaluated on each leaf.

    Returns:
        True if `predicate(leaf)` holds for every leaf, False otherwise.
    """
    return pytree_fold_map(leaves, BOOL_ALL_MONOID, predicate)


def pytree_leaves_any(
    leaves: Sequence[_T],
    predicate: Callable[[_T], bool],
) -> bool:
    """Evaluate existential quantification across `leaves` via `BOOL_ANY_MONOID`.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        predicate: Boolean predicate evaluated on each leaf.

    Returns:
        True if `predicate(leaf)` holds for at least one leaf, False otherwise.
    """
    return pytree_fold_map(leaves, BOOL_ANY_MONOID, predicate)


def pytree_leaves_sum(
    leaves: Sequence[_T],
    project: Callable[[_T], float],
) -> float:
    """Accumulate scalar projections across `leaves` via `FLOAT_SUM_MONOID`.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        project: Scalar projection mapping each leaf to a `float`.

    Returns:
        Monoidal sum across all projected leaves (`0.0` when `leaves` is empty).
    """
    return pytree_fold_map(leaves, FLOAT_SUM_MONOID, project)


def prove_optax_graph_acyclic(
    graph: LogicalGraph,
) -> Result[ZeroOptaxDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Prove that `graph` is a topologically sorted DAG, returning `ProvenGraph[AcyclicSortedPhase]`.

    Args:
        graph: Candidate `LogicalGraph` to prove acyclic.

    Returns:
        `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(IrUpstreamDomainFault)`.
    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        cycle_nodes = tuple(NodeId(nid) for nid in graph.nodes)
        return Err(
            IrUpstreamDomainFault(
                GraphCycleDiagnosticError(
                    cycle_nodes=cycle_nodes,
                    message=str(acyclic_res.error),
                )
            )
        )
    return Ok(acyclic_res.value)


def optimize_proven_optax_graph(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> ProvenGraph[AcyclicSortedPhase]:
    """Apply `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE` (shape/const prop + CSE + DCE) to `proven`.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        Optimized `ProvenGraph[AcyclicSortedPhase]` witness.
    """
    return ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE.apply_acyclic(proven)


def upgrade_optax_graph_schema(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> Result[ZeroOptaxDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
    """Upgrade `ProvenGraph[AcyclicSortedPhase]` to cumulative `ProvenGraph[AcyclicAndSchemaPhase]`.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        `Ok(ProvenGraph[AcyclicAndSchemaPhase])` or `Err(IrUpstreamDomainFault)`.
    """
    schema_val = upgrade_to_schema_valid(proven)
    if isinstance(schema_val, Invalid):
        return Err(
            IrUpstreamDomainFault(
                SchemaValidationBatchError(diagnostics=schema_val.errors)
            )
        )
    return Ok(schema_val.value)


def upgrade_optax_graph_sharding(
    proven: ProvenGraph[AcyclicAndSchemaPhase],
) -> Result[ZeroOptaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Upgrade `ProvenGraph[AcyclicAndSchemaPhase]` to cumulative `ProvenGraph[AcyclicSchemaShardingPhase]`.

    Args:
        proven: Acyclic and schema-valid graph proof witness.

    Returns:
        `Ok(ProvenGraph[AcyclicSchemaShardingPhase])` or `Err(IrUpstreamDomainFault)`.
    """
    sharding_val = upgrade_to_sharding_valid(proven)
    if isinstance(sharding_val, Invalid):
        return Err(
            IrUpstreamDomainFault(
                ShardingValidationBatchError(diagnostics=sharding_val.errors)
            )
        )
    return Ok(sharding_val.value)


def compile_verified_optax_graph(
    graph: LogicalGraph,
) -> Result[ZeroOptaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Execute acyclic proof, canonical optimization, schema validation, and sharding validation.

    Args:
        graph: Candidate `LogicalGraph` to verify and optimize.

    Returns:
        `Ok(ProvenGraph[AcyclicSchemaShardingPhase])` or `Err(ZeroOptaxDomainError)`.
    """
    acyclic_res = prove_optax_graph_acyclic(graph)
    if isinstance(acyclic_res, Err):
        return acyclic_res
    optimized = optimize_proven_optax_graph(acyclic_res.value)
    schema_res = upgrade_optax_graph_schema(optimized)
    if isinstance(schema_res, Err):
        return schema_res
    return upgrade_optax_graph_sharding(schema_res.value)


def freeze_optax_graph(graph: LogicalGraph) -> FrozenLogicalGraph:
    """Freeze a mutable `LogicalGraph` into an immutable, hashable `FrozenLogicalGraph`.

    Args:
        graph: Mutable `LogicalGraph` instance.

    Returns:
        Immutable `FrozenLogicalGraph` supporting `FROZEN_LOGICAL_GRAPH_EQ` and `FROZEN_LOGICAL_GRAPH_HASH`.
    """
    return freeze_graph(graph)


__all__ = [
    "BOOL_ALL_MONOID",
    "BOOL_ANY_MONOID",
    "DIAGNOSTIC_TUPLE_MONOID",
    "FLOAT_EQ",
    "FLOAT_HASH",
    "FLOAT_ORD",
    "FLOAT_SUM_MONOID",
    "FROZEN_LOGICAL_GRAPH_EQ",
    "FROZEN_LOGICAL_GRAPH_HASH",
    "MASKED_NODE_EQ",
    "MASKED_NODE_HASH",
    "MASKED_NODE_PRETTY",
    "SERIALIZED_LEAF_CODEC",
    "SERIALIZED_TENSOR_LEAF_EQ",
    "SERIALIZED_TENSOR_LEAF_PRETTY",
    "AcyclicAndSchemaPhase",
    "AcyclicSchemaShardingPhase",
    "AcyclicSortedPhase",
    "FrozenLogicalGraph",
    "Ord",
    "ProvenGraph",
    "build_transformation_monoid",
    "compile_verified_optax_graph",
    "freeze_optax_graph",
    "optimize_proven_optax_graph",
    "prove_optax_graph_acyclic",
    "pytree_fold_map",
    "pytree_leaves_all",
    "pytree_leaves_any",
    "pytree_leaves_sum",
    "tuple_eq",
    "tuple_monoid",
    "tuple_ord",
    "upgrade_optax_graph_schema",
    "upgrade_optax_graph_sharding",
]
