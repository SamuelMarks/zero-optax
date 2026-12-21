"""Comprehensive unit and algebraic law tests for `zero_optax._algebra`, structural protocols, and Optax v0.2.9 parity."""

from __future__ import annotations

from typing import NamedTuple
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import optax
import pytest
import zero_chex
import zero_jax
from ml_switcheroo_compiler.contracts import CheckedIso
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    DTypeValidationError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops import array as compiler_array
from ml_switcheroo_ir import (
    LogicalGraph,
    LogicalNode,
)
from ml_switcheroo_ir.validation.core import ValidationError, ValidationLevel
from ml_switcheroo_types import (
    DeviceType,
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    NonEmpty,
    Ok,
    Ordering,
    Valid,
    tree_structure,
)
from zero_chex.dataclasses import MappableDataclassMixin
from zero_jax._algebra.dialect import ZERO_JAX_TENSOR_ISO
from zero_jax._types import PyTree as JaxPyTree
from zero_jax.numpy import ndarray as JaxArray

import zero_optax
import zero_optax._algebra as alg
from tests._protocol_doubles import (
    MockFrozenDict,
    MockLoRAParam,
    MockOfTypeFilter,
    MockOrbaxFuture,
    MockParam,
    MockStateMapping,
    ensure_jax_array,
)
from tests.utils import assert_allclose_optax, get_tree_item
from zero_optax._algebra import dialect as dialect_mod
from zero_optax._algebra import witnesses as witnesses_mod
from zero_optax._tree import (
    _coerce_pytree_child,
    _coerce_submask,
    _is_optax_leaf,
    _replace_variable_leaf,
    asarray,
    concrete_dim,
    evaluate_filter_mask_tree,
    logsumexp,
    reduce_sum,
    tree_leaves,
)
from zero_optax._types import (
    ArrayLike,
    AttrKeyEntry,
    DictKeyEntry,
    FlattenedIndexKeyEntry,
    MaskedNode,
    Params,
    PyTree,
    SequenceKeyEntry,
    SerializedTensorLeaf,
    StateDictTree,
    VariableLeafProtocol,
    is_filter_spec_object,
    is_mask_fn,
    to_filter_predicate,
)
from zero_optax.base import (
    EmptyState,
    ScaleByScheduleState,
    _OptStateDataclassBase,
    _unwrap_orbax_state_dict,
    opt_state_from_state_dict,
    opt_state_to_state_dict,
)
from zero_optax.combine import (
    GRADIENT_TRANSFORMATION_MONOID,
    _is_label_filter_spec,
    _is_partition_labels_fn,
    _resolve_filter_label_map_on_params,
)
from zero_optax.schedules.schedule import (
    _coerce_hyperparams_dict,
    _coerce_hyperparams_states_dict,
)
from zero_optax.update import _to_chex_struct_tree


@zero_chex.dataclass
class _AlgebraChexNode(MappableDataclassMixin):
    """Mappable dataclass container for testing structural projections.

    Attributes:
        w: Weight tensor leaf.
        b: Bias tensor leaf.
    """

    w: Tensor
    b: Tensor

    def __getitem__(self, key: str) -> Tensor:
        """Return field `key`.

        Args:
            key: Field identifier (`'w'` or `'b'`).

        Returns:
            Field tensor value.
        """
        if key == "w":
            return self.w
        if key == "b":
            return self.b
        raise KeyError(key)

    def chex_field_values(self) -> tuple[Tensor, ...]:
        """Return `(self.w, self.b)`.

        Returns:
            Tuple of field tensor values.
        """
        return (self.w, self.b)


class _PairTuple(NamedTuple):
    """Sample `NamedTuple` container for PyTree projection coverage.

    Attributes:
        first: First PyTree element.
        second: Second PyTree element.
    """

    first: PyTree
    second: PyTree


class _BareVarLeaf:
    """Minimal `VariableLeafProtocol` without `has_metadata` (`MetadataVariableLeafProtocol`)."""

    _v: Tensor

    def __init__(self, value: PyTree = None) -> None:
        """Initialize `_BareVarLeaf`.

        Args:
            value: Stored value.
        """
        self._v = value if isinstance(value, Tensor) else asarray(0.0)

    @property
    def value(self) -> ArrayLike:
        """Return stored value.

        Returns:
            Stored `ArrayLike` value.
        """
        return self._v

    def copy(self) -> VariableLeafProtocol:
        """Return an independent copy.

        Returns:
            Copied `VariableLeafProtocol`.
        """
        return _BareVarLeaf(self._v)

    def replace(self) -> VariableLeafProtocol:
        """Return a replaced copy.

        Returns:
            Updated `VariableLeafProtocol`.
        """
        return _BareVarLeaf(self._v)


def test_zero_optax_domain_error_sum_type_catamorphism_and_boundaries() -> None:
    """Test all 11 `ZeroOptaxDomainError` variants, `fold_zero_optax_error`, `Eq`/`Pretty`, and boundary projections."""
    f_ir = alg.IrUpstreamDomainFault(
        IdentifierParseError(
            kind=IdentifierKind.NODE_ID,
            raw_value="",
            reason="empty node id",
        )
    )
    f_comp = alg.CompilerUpstreamDomainFault(
        InvariantViolationFault(
            subsystem="zero_optax.test",
            invariant="positive_rank",
            context="rank=0",
        )
    )
    f_state = alg.OptStateTypeDomainFault(
        expected_state="ScaleState",
        actual_type="EmptyState",
        transform_name="scale",
    )
    f_params = alg.MissingParamsDomainFault(
        transform_name="adamw",
        detail="`params` must be provided.",
    )
    f_hyper = alg.HyperparameterDomainFault(
        param_name="sync_period",
        actual_repr="0",
        constraint="sync_period >= 1",
    )
    f_pytree_val = alg.PyTreeStructureDomainFault(
        context="tree_map",
        detail="arity mismatch",
        is_type_error=False,
    )
    f_pytree_type = alg.PyTreeStructureDomainFault(
        context="opt_state_from_state_dict",
        detail="cannot restore",
        is_type_error=True,
    )
    f_lookup = alg.StateLookupKeyDomainFault(
        key="lr",
        reason="key 'lr' missing",
    )
    f_shape = alg.ShapeRankDomainFault(
        actual_shape=(2, 3, 4),
        expected_pattern="(n, m)",
        operation="cost_matrix must be 2D",
    )
    f_coerce = alg.ArrayCoercionDomainFault(
        actual_type="NoneType",
        detail="Unsupported ArrayLike",
    )
    f_ls_val = alg.LinesearchDomainFault(
        detail="missing value_fn",
        is_type_error=False,
    )
    f_ls_type = alg.LinesearchDomainFault(
        detail="invalid linesearch state",
        is_type_error=True,
    )
    f_batch_type = alg.BatchZeroOptaxFault(
        errors=NonEmpty(head=f_state, tail=(f_hyper,))
    )
    f_batch_key = alg.BatchZeroOptaxFault(
        errors=NonEmpty(head=f_lookup, tail=(f_hyper,))
    )
    f_batch_val = alg.BatchZeroOptaxFault(
        errors=NonEmpty(head=f_hyper, tail=(f_shape,))
    )

    all_variants: tuple[alg.ZeroOptaxDomainError, ...] = (
        f_ir,
        f_comp,
        f_state,
        f_params,
        f_hyper,
        f_pytree_val,
        f_pytree_type,
        f_lookup,
        f_shape,
        f_coerce,
        f_ls_val,
        f_ls_type,
        f_batch_type,
        f_batch_key,
        f_batch_val,
    )
    for err in all_variants:
        assert alg.ZERO_OPTAX_ERROR_EQ.eq(err, err) is True
        rendered = alg.ZERO_OPTAX_ERROR_PRETTY.render(err)
        assert isinstance(rendered, str) and len(rendered) > 0

    assert isinstance(alg.to_optax_exception(f_ir), ValueError)
    assert isinstance(alg.to_optax_exception(f_comp), ValueError)
    assert isinstance(alg.to_optax_exception(f_state), TypeError)
    assert isinstance(alg.to_optax_exception(f_params), ValueError)
    assert isinstance(alg.to_optax_exception(f_hyper), ValueError)
    assert isinstance(alg.to_optax_exception(f_pytree_val), ValueError)
    assert isinstance(alg.to_optax_exception(f_pytree_type), TypeError)
    assert isinstance(alg.to_optax_exception(f_lookup), KeyError)
    assert isinstance(alg.to_optax_exception(f_shape), ValueError)
    assert isinstance(alg.to_optax_exception(f_coerce), TypeError)
    assert isinstance(alg.to_optax_exception(f_ls_val), ValueError)
    assert isinstance(alg.to_optax_exception(f_ls_type), TypeError)
    assert isinstance(alg.to_optax_exception(f_batch_type), TypeError)
    assert isinstance(alg.to_optax_exception(f_batch_key), KeyError)
    assert isinstance(alg.to_optax_exception(f_batch_val), ValueError)

    with pytest.raises(TypeError, match="Expected ScaleState"):
        alg.raise_optax_domain_error(f_state)

    assert alg.raise_optax_boundary(Ok(123)) == 123
    with pytest.raises(KeyError):
        alg.raise_optax_boundary(Err(f_lookup))

    assert alg.raise_optax_validation_boundary(Valid("ok")) == "ok"
    with pytest.raises(ValueError, match="sync_period"):
        alg.raise_optax_validation_boundary(Invalid(NonEmpty(head=f_hyper)))
    with pytest.raises(ValueError, match="cost_matrix"):
        alg.raise_optax_validation_boundary(
            Invalid(NonEmpty(head=f_hyper, tail=(f_shape,)))
        )


def test_validated_newtype_identifiers_and_smart_constructors() -> None:
    """Cover all `NewType` smart constructors and error branches in `_algebra/identifiers.py`."""
    ax_pos = alg.validate_axis_index(1, 3, "sum")
    assert isinstance(ax_pos, Ok) and int(ax_pos.value) == 1
    ax_neg = alg.validate_axis_index(-1, 3, "sum")
    assert isinstance(ax_neg, Ok) and int(ax_neg.value) == 2
    assert isinstance(alg.validate_axis_index(True, 3, "sum"), Err)
    assert isinstance(alg.validate_axis_index(0, 0, "sum"), Err)
    assert isinstance(alg.validate_axis_index(3, 3, "sum"), Err)
    assert isinstance(alg.validate_axis_index(-4, 3, "sum"), Err)

    sh_ok = alg.validate_shape_dims((2, 0, 4), "reshape")
    assert isinstance(sh_ok, Valid) and tuple(sh_ok.value) == (2, 0, 4)
    sh_bad = alg.validate_shape_dims((True, -3, 2), "reshape")
    assert isinstance(sh_bad, Invalid) and len(sh_bad.errors.tail) == 1

    st_ok = alg.validate_positive_steps(4, param_name="sync_period")
    assert isinstance(st_ok, Ok) and int(st_ok.value) == 4
    assert isinstance(alg.validate_positive_steps(0), Err)
    assert isinstance(alg.validate_positive_steps(True, message="no bool"), Err)

    sc_ok = alg.validate_non_negative_scalar(0.0)
    assert isinstance(sc_ok, Ok) and float(sc_ok.value) == 0.0
    assert isinstance(alg.validate_non_negative_scalar(True), Err)
    assert isinstance(alg.validate_non_negative_scalar(False, message="bad bool"), Err)
    assert isinstance(alg.validate_non_negative_scalar(-0.5), Err)
    assert isinstance(alg.validate_non_negative_scalar(float("nan")), Err)

    dec_ok = alg.validate_decay_rate(1.0, allow_one=True)
    assert isinstance(dec_ok, Ok) and float(dec_ok.value) == 1.0
    assert isinstance(alg.validate_decay_rate(1.0, allow_one=False), Err)
    assert isinstance(alg.validate_decay_rate(True), Err)
    assert isinstance(alg.validate_decay_rate(-0.1), Err)
    assert isinstance(alg.validate_decay_rate(1.2), Err)
    assert isinstance(alg.validate_decay_rate(float("nan")), Err)

    key_ok = alg.parse_hyperparam_key("learning_rate")
    assert isinstance(key_ok, Ok) and str(key_ok.value) == "learning_rate"
    assert isinstance(alg.parse_hyperparam_key(""), Err)
    assert isinstance(alg.parse_hyperparam_key("123invalid"), Err)

    # Verify Tier-0 ml_switcheroo_types hyperparameter boundaries (0.0, -0.0, 1.0, negative, NaN, inf, SeedU32)
    nn_zero = alg.validate_non_negative_scalar(-0.0)
    assert isinstance(nn_zero, Ok) and float(nn_zero.value) == 0.0
    assert isinstance(alg.validate_non_negative_scalar(float("inf")), Err)
    assert isinstance(alg.parse_non_negative_float(0.0), Ok)
    assert isinstance(alg.parse_non_negative_float(-1e-9), Err)
    assert isinstance(alg.parse_non_negative_float(float("nan")), Err)
    assert isinstance(alg.parse_unit_interval_float(0.0), Ok)
    assert isinstance(alg.parse_unit_interval_float(1.0), Ok)
    assert isinstance(alg.parse_unit_interval_float(-0.001), Err)
    assert isinstance(alg.parse_unit_interval_float(1.001), Err)
    assert isinstance(alg.parse_unit_interval_float(float("nan")), Err)
    seed_ok = alg.validate_seed_u32(0)
    assert isinstance(seed_ok, Ok) and int(seed_ok.value) == 0
    seed_max = alg.validate_seed_u32((1 << 32) - 1)
    assert isinstance(seed_max, Ok) and int(seed_max.value) == (1 << 32) - 1
    assert isinstance(alg.validate_seed_u32(-1), Err)
    assert isinstance(alg.validate_seed_u32(1 << 32), Err)
    assert isinstance(alg.validate_seed_u32(True), Err)

    # Verify Tier-0 FLOAT_{EQ,ORD,HASH}, tuple_eq/tuple_ord, TreeDef, and ScalarTangentElem witnesses
    assert alg.FLOAT_EQ.eq(float("nan"), float("nan")) is True
    assert alg.FLOAT_ORD.compare(0.25, 0.75) is Ordering.LT
    assert isinstance(alg.FLOAT_HASH.hash_value(0.5), int)
    t_eq = alg.tuple_eq(alg.FLOAT_EQ)
    t_ord = alg.tuple_ord(alg.FLOAT_ORD)
    assert t_eq.eq((0.0, 1.0), (0.0, 1.0)) is True
    assert t_ord.compare((0.0, 0.5), (0.0, 1.0)) is Ordering.LT

    tdef_a = tree_structure({"w": 1, "b": 2})
    tdef_b = tree_structure({"w": 10, "b": 20})
    assert isinstance(tdef_a, alg.TreeDef)
    assert alg.TREE_DEF_EQ.eq(tdef_a, tdef_b) is True
    assert isinstance(alg.TREE_DEF_HASH.hash_value(tdef_a), int)
    assert isinstance(alg.TREE_DEF_PRETTY.render(tdef_a), str)

    t_zero = alg.SCALAR_TANGENT_MONOID.empty()
    t_sym = alg.ScalarTangentElem(kind=alg.TangentKind.VALUE, value=2.5)
    t_comb = alg.SCALAR_TANGENT_MONOID.semigroup.combine(t_zero, t_sym)
    assert alg.SCALAR_TANGENT_EQ.eq(t_comb, t_sym) is True
    assert (
        alg.ZERO_OPTAX_DIALECT_CONTRACT.state_paradigm is alg.StateParadigm.PURE_PYTREE
    )
    assert alg.ZERO_OPTAX_DIALECT_CONTRACT.spatial_layout is alg.SpatialLayout.NHWC


def test_frontend_dialect_contract_laws_and_defensive_branches() -> None:
    """Verify `ZERO_OPTAX_DIALECT_CONTRACT` laws and all defensive `Err` branches in `dialect.py`."""
    law_res = dialect_mod.verify_zero_optax_dialect_contract()
    assert isinstance(law_res, Valid)

    j_arr = ensure_jax_array([1.0, 2.0])
    iso_err: Err[CompilerDomainError] = Err(
        InvariantViolationFault(
            subsystem="zero_optax.test",
            invariant="iso",
            context="synthetic failure",
        )
    )
    dtype_err: Err[DTypeValidationError] = Err(
        DTypeValidationError(raw_dtype="bad", reason="unsupported")
    )
    patched_iso: CheckedIso[JaxArray, Tensor] = CheckedIso(
        to_target=lambda _arr: iso_err,
        from_target=ZERO_JAX_TENSOR_ISO.from_target,
    )
    with patch.object(dialect_mod, "ZERO_JAX_TENSOR_ISO", patched_iso):
        fallback_t = dialect_mod.jax_array_to_compiler_tensor(j_arr)
        assert isinstance(fallback_t, Tensor) and fallback_t.shape == (2,)

    with patch.object(dialect_mod, "parse_dtype_result", return_value=dtype_err):
        assert isinstance(dialect_mod.ZERO_OPTAX_TENSOR_ISO.to_target(j_arr), Err)

    fp8_tensor = Tensor(
        np.array([1.0], dtype=np.float32),
        TensorConfig((1,), CompilerDType.float8_e5m2, CompilerDevice("cpu", 0)),
    )
    assert isinstance(dialect_mod.ZERO_OPTAX_TENSOR_ISO.from_target(fp8_tensor), Err)

    assert (
        dialect_mod.ZERO_OPTAX_DTYPE_CODEC.encode("DType.float64")
        == CompilerDType.float64
    )
    assert (
        dialect_mod.ZERO_OPTAX_DTYPE_CODEC.encode("unknown_dt") == CompilerDType.float32
    )
    assert isinstance(
        dialect_mod.ZERO_OPTAX_DTYPE_CODEC.decode(CompilerDType.string), Err
    )

    neg_dev = CompilerDevice.model_construct(device_type=DeviceType.CPU, index=-1)
    assert isinstance(dialect_mod.ZERO_OPTAX_DEVICE_CODEC.decode(neg_dev), Err)

    bad_key = ensure_jax_array([1, 2, 3])
    good_key = JaxArray(compiler_array([0, 1], dtype=CompilerDType.int32))
    assert isinstance(dialect_mod.ZERO_OPTAX_RNG_WITNESS.split_key(bad_key, 2), Err)
    assert isinstance(dialect_mod.ZERO_OPTAX_RNG_WITNESS.split_key(good_key, 0), Err)
    assert isinstance(
        dialect_mod.ZERO_OPTAX_RNG_WITNESS.to_canonical_seed(bad_key), Err
    )
    bad_seed_t = compiler_array([1, 2, 3], dtype=CompilerDType.int32)
    assert isinstance(
        dialect_mod.ZERO_OPTAX_RNG_WITNESS.from_canonical_seed(bad_seed_t), Err
    )

    samples = dialect_mod.build_default_optax_dialect_samples()
    mod = samples.sample_modules[0]
    func_res = dialect_mod.functionalize_optax_module(mod)
    assert isinstance(func_res, Ok)
    f_mod = func_res.value

    t0 = samples.sample_inputs[0]
    assert isinstance(f_mod.reconstruct([t0], f_mod.non_trainable_buffers), Err)
    assert isinstance(f_mod.reconstruct({"w": [t0]}, f_mod.non_trainable_buffers), Err)
    assert isinstance(f_mod.reconstruct(f_mod.trainable_params, [t0]), Err)

    assert isinstance(
        f_mod.pure_forward([t0], f_mod.non_trainable_buffers, samples.sample_inputs),
        Err,
    )
    assert isinstance(
        f_mod.pure_forward(f_mod.trainable_params, f_mod.non_trainable_buffers, ()),
        Err,
    )


def test_typeclass_witnesses_monoid_laws_codecs_and_proven_graph() -> None:
    """Verify `GRADIENT_TRANSFORMATION_MONOID` laws, `SERIALIZED_LEAF_CODEC`, PyTree folds, and `ProvenGraph`."""
    params: dict[str, PyTree] = {"w": asarray([1.0, -2.0]), "b": asarray([0.5])}
    grads: dict[str, PyTree] = {"w": asarray([0.2, -0.4]), "b": asarray([0.1])}

    t1 = zero_optax.scale(2.0)
    t2 = zero_optax.add_decayed_weights(0.1)
    t3 = zero_optax.scale(-0.05)

    unit = GRADIENT_TRANSFORMATION_MONOID.empty()
    left_id = GRADIENT_TRANSFORMATION_MONOID.semigroup.combine(unit, t1)
    right_id = GRADIENT_TRANSFORMATION_MONOID.semigroup.combine(t1, unit)
    u_base, _ = t1.update(grads, t1.init(params), params)
    u_left, _ = left_id.update(grads, left_id.init(params), params)
    u_right, _ = right_id.update(grads, right_id.init(params), params)
    assert_allclose_optax(get_tree_item(u_left, "w"), get_tree_item(u_base, "w"))
    assert_allclose_optax(get_tree_item(u_right, "w"), get_tree_item(u_base, "w"))

    lhs_assoc = GRADIENT_TRANSFORMATION_MONOID.semigroup.combine(
        GRADIENT_TRANSFORMATION_MONOID.semigroup.combine(t1, t2),
        t3,
    )
    rhs_assoc = GRADIENT_TRANSFORMATION_MONOID.semigroup.combine(
        t1,
        GRADIENT_TRANSFORMATION_MONOID.semigroup.combine(t2, t3),
    )
    u_lhs, _ = lhs_assoc.update(grads, lhs_assoc.init(params), params)
    u_rhs, _ = rhs_assoc.update(grads, rhs_assoc.init(params), params)
    assert_allclose_optax(get_tree_item(u_lhs, "w"), get_tree_item(u_rhs, "w"))
    assert_allclose_optax(get_tree_item(u_lhs, "b"), get_tree_item(u_rhs, "b"))

    assert witnesses_mod.DIAGNOSTIC_TUPLE_MONOID.mconcat([("a",), ("b", "c")]) == (
        "a",
        "b",
        "c",
    )
    mn = MaskedNode()
    assert witnesses_mod.MASKED_NODE_EQ.eq(mn, MaskedNode()) is True
    assert isinstance(witnesses_mod.MASKED_NODE_HASH.hash_value(mn), int)
    assert witnesses_mod.MASKED_NODE_PRETTY.render(mn) == "MaskedNode"

    leaf_2d = SerializedTensorLeaf(
        data=[[1.0, 2.0], [3.0, 4.0]], shape=(2, 2), dtype="float32"
    )
    assert leaf_2d.ndim == 2
    assert leaf_2d.size == 4
    assert leaf_2d.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert b'"shape":[2,2]' in leaf_2d.tobytes()
    assert witnesses_mod.SERIALIZED_TENSOR_LEAF_EQ.eq(leaf_2d, leaf_2d) is True
    assert "SerializedTensorLeaf" in witnesses_mod.SERIALIZED_TENSOR_LEAF_PRETTY.render(
        leaf_2d
    )

    wire = witnesses_mod.SERIALIZED_LEAF_CODEC.encode(leaf_2d)
    dec_ok = witnesses_mod.SERIALIZED_LEAF_CODEC.decode(wire)
    assert isinstance(dec_ok, Ok) and witnesses_mod.SERIALIZED_TENSOR_LEAF_EQ.eq(
        dec_ok.value, leaf_2d
    )
    assert isinstance(
        witnesses_mod.SERIALIZED_LEAF_CODEC.decode(
            {"dtype": "", "shape": [], "data": 1}
        ),
        Err,
    )
    assert isinstance(
        witnesses_mod.SERIALIZED_LEAF_CODEC.decode(
            {"dtype": "float32", "shape": [True], "data": [1.0]}
        ),
        Err,
    )
    assert isinstance(
        witnesses_mod.SERIALIZED_LEAF_CODEC.decode(
            {"dtype": "float32", "shape": [1], "data": [{"bad": 1}]}
        ),
        Err,
    )
    assert witnesses_mod._coerce_nested_scalar_list({"bad": 1}) == 0.0

    nums = [1.5, 2.5, 3.0]
    assert witnesses_mod.pytree_leaves_all(nums, lambda x: x > 0.0) is True
    assert witnesses_mod.pytree_leaves_any(nums, lambda x: x > 2.8) is True
    assert witnesses_mod.pytree_leaves_sum(nums, lambda x: x) == 7.0

    # ProvenGraph: valid DAG, cyclic graph, schema error, sharding error
    dag = LogicalGraph(name="optax_step")
    dag.nodes["g"] = LogicalNode(
        id="g", op_type="Input", inputs=[], shape_metadata=(2,)
    )
    dag.nodes["u"] = LogicalNode(
        id="u", op_type="Neg", inputs=["g"], shape_metadata=(2,)
    )
    dag.outputs.append("u")

    compiled = witnesses_mod.compile_verified_optax_graph(dag)
    assert isinstance(compiled, Ok)
    frozen = witnesses_mod.freeze_optax_graph(compiled.value.thaw())
    assert witnesses_mod.FROZEN_LOGICAL_GRAPH_EQ.eq(frozen, frozen) is True
    assert isinstance(witnesses_mod.FROZEN_LOGICAL_GRAPH_HASH.hash_value(frozen), int)

    cyc = LogicalGraph(name="cyclic_step")
    cyc.nodes["a"] = LogicalNode(
        id="a", op_type="Neg", inputs=["b"], shape_metadata=(2,)
    )
    cyc.nodes["b"] = LogicalNode(
        id="b", op_type="Neg", inputs=["a"], shape_metadata=(2,)
    )
    assert isinstance(witnesses_mod.compile_verified_optax_graph(cyc), Err)

    v_err = NonEmpty(
        head=ValidationError(
            node_id="u",
            attribute="op_type",
            message="schema err",
            level=ValidationLevel.ERROR,
        )
    )
    with patch.object(
        witnesses_mod, "upgrade_to_schema_valid", return_value=Invalid(v_err)
    ):
        assert isinstance(witnesses_mod.compile_verified_optax_graph(dag), Err)

    with patch.object(
        witnesses_mod, "upgrade_to_sharding_valid", return_value=Invalid(v_err)
    ):
        assert isinstance(witnesses_mod.compile_verified_optax_graph(dag), Err)


def test_structural_protocols_serialization_filters_and_tree_helpers() -> None:
    """Cover remaining structural protocol, key-entry, serialization, and PyTree helper branches."""
    assert AttrKeyEntry("count").name == "count"
    assert DictKeyEntry("w").key == "w"
    assert SequenceKeyEntry(0).idx == 0
    assert FlattenedIndexKeyEntry(1).key == 1

    mn = MaskedNode()
    assert mn.__orbax_state_type__ == "MaskedNode"
    sched_st = ScaleByScheduleState(count=asarray(2))
    assert sched_st.__orbax_state_type__ == "ScaleByScheduleState"

    class _IntListSubclass(list[int]):
        """Typed `list[int]` subclass for testing container exclusion in `is_filter_spec_object`."""

    assert is_filter_spec_object(_IntListSubclass) is False
    assert is_filter_spec_object(MockParam) is True
    assert is_mask_fn(MockOfTypeFilter(MockParam)) is False
    assert is_mask_fn(lambda _p: True) is True

    pred_proto = to_filter_predicate(MockOfTypeFilter(MockLoRAParam))
    assert pred_proto(("a",), MockLoRAParam(1.0)) is True
    assert to_filter_predicate(True)(("a",), 1.0) is True
    assert to_filter_predicate(False)(("a",), 1.0) is False
    assert to_filter_predicate(None)(("a",), 1.0) is False
    assert to_filter_predicate("layer/kernel")(("layer", "kernel"), 1.0) is True
    assert to_filter_predicate("layer.kernel")(("layer", "kernel"), 1.0) is True
    assert to_filter_predicate("kern")(("layer", "kernel"), 1.0) is True
    assert to_filter_predicate(MockParam)(("a",), MockParam(1.0)) is True
    assert to_filter_predicate(lambda path, _v: len(path) == 1)(("w",), 1.0) is True

    assert concrete_dim(4) == 4
    assert concrete_dim("8") == 8

    bare_leaf = _BareVarLeaf(asarray([1.0]))
    replaced_bare = _replace_variable_leaf(bare_leaf, asarray([2.0]))
    assert isinstance(replaced_bare, _BareVarLeaf)

    assert _coerce_pytree_child({"k": 1.0}) == {"k": 1.0}
    assert _coerce_pytree_child((1.0, 2.0)) == (1.0, 2.0)
    assert _coerce_pytree_child([1.0, 2.0]) == [1.0, 2.0]
    assert _is_optax_leaf(None) is True
    assert _is_optax_leaf(mn) is True

    ser_leaf = SerializedTensorLeaf(data=1.0, shape=(), dtype="float32")
    assert evaluate_filter_mask_tree(lambda _p, _v: True, ser_leaf) is True
    assert _coerce_submask(MockFrozenDict({"a": True})) == {"a": True}

    # Test logsumexp traced branch under zero_jax.grad
    def _lse_loss(*args: JaxPyTree, **kwargs: JaxPyTree) -> JaxPyTree:
        """Differentiate `logsumexp` under `zero_jax.grad`.

        Args:
            *args: Positional `(x,)`.
            **kwargs: Unused keyword arguments.

        Returns:
            Scalar `Tensor` output.
        """
        del kwargs
        x_in = args[0]
        assert isinstance(x_in, (JaxArray, Tensor))
        return reduce_sum(logsumexp(x_in, axis=-1))

    g_lse = zero_jax.grad(_lse_loss)(asarray([[1.0, 2.0]]))
    assert isinstance(g_lse, (JaxArray, Tensor)) and g_lse.shape == (1, 2)

    # Test 0-D bool/int/float serialization, SerializedTensorLeaf pass-through, and tuple/list state dicts
    bool_0d = asarray(True, dtype="bool")
    int_0d = asarray(5, dtype="int32")
    float_0d = asarray(2.5, dtype="float32")
    already_ser = SerializedTensorLeaf(data=1.0, shape=(), dtype="float32")
    composite_state: PyTree = (
        [bool_0d, int_0d, float_0d],
        already_ser,
        mn,
        _AlgebraChexNode(w=asarray([1.0]), b=asarray([2.0])),
    )
    ser_tree = opt_state_to_state_dict(composite_state)
    assert isinstance(ser_tree, tuple)
    restored_comp = opt_state_from_state_dict(
        (
            [bool_0d, int_0d, float_0d],
            float_0d,
            mn,
            {"w": asarray([0.0]), "b": asarray([0.0])},
        ),
        MockOrbaxFuture(ser_tree),
    )
    assert isinstance(restored_comp, tuple)
    assert isinstance(restored_comp[2], MaskedNode)
    raw_tup: StateDictTree = (1, [2])
    assert _unwrap_orbax_state_dict(raw_tup) == (1, [2])

    # Test _to_chex_struct_tree across all container variants
    chex_proj = _to_chex_struct_tree(
        (
            mn,
            _AlgebraChexNode(w=asarray([1.0]), b=asarray([2.0])),
            MockStateMapping({"k": asarray(1.0)}),
            _PairTuple(first=[asarray(1.0), None], second={"a": 2.0}),
        )
    )
    assert isinstance(chex_proj, tuple)

    # Test combine.py and schedules/schedule.py helper branches
    assert _is_label_filter_spec(int) is False
    assert _is_label_filter_spec(MockParam) is True
    assert _is_partition_labels_fn(MockOfTypeFilter(MockParam)) is False
    assert _is_partition_labels_fn(lambda _p: "a") is True
    assert (
        _resolve_filter_label_map_on_params(
            {"g": MockOfTypeFilter(MockParam)}, "fallback", ser_leaf
        )
        == "fallback"
    )
    assert _coerce_hyperparams_dict({"a": "non_numeric_str"})["a"] is not None
    assert (
        _coerce_hyperparams_states_dict({"s": ScaleByScheduleState(count=asarray(1))})[
            "s"
        ]
        is not None
    )


def test_optax_v029_new_optimizers_and_lookahead_class_parity() -> None:
    """Verify numerical parity against upstream `optax==0.2.9` for `nadagrad`, `nadam`, `nadamw`, `adabelief(weight_decay)`, `sm3(eps)`, and `Lookahead`."""
    p_np_w = np.array([1.2, -0.8], dtype=np.float32)
    p_np_b = np.array([0.3], dtype=np.float32)
    g_np_w = np.array([0.25, -0.15], dtype=np.float32)
    g_np_b = np.array([-0.05], dtype=np.float32)

    z_params: dict[str, PyTree] = {"w": asarray(p_np_w), "b": asarray(p_np_b)}
    z_grads: dict[str, PyTree] = {"w": asarray(g_np_w), "b": asarray(g_np_b)}
    ref_params = {"w": jnp.array(p_np_w), "b": jnp.array(p_np_b)}
    ref_grads = {"w": jnp.array(g_np_w), "b": jnp.array(g_np_b)}

    nad_tx = zero_optax.nadagrad(0.05)
    nad_u, _ = nad_tx.update(z_grads, nad_tx.init(z_params), z_params)
    assert get_tree_item(nad_u, "w").shape == (2,)

    parity_pairs = [
        (zero_optax.nadam(0.02), optax.nadam(0.02)),
        (
            zero_optax.nadamw(0.02, weight_decay=0.05),
            optax.nadamw(0.02, weight_decay=0.05),
        ),
        (
            zero_optax.adabelief(
                0.02,
                weight_decay=0.1,
                weight_decay_mask={"w": True, "b": False},
                nesterov=True,
            ),
            optax.adabelief(
                0.02,
                weight_decay=0.1,
                weight_decay_mask={"w": True, "b": False},
                nesterov=True,
            ),
        ),
        (
            zero_optax.sm3(0.05, momentum=0.9, eps=1e-5),
            optax.sm3(0.05, momentum=0.9, eps=1e-5),
        ),
    ]

    for z_tx, ref_tx in parity_pairs:
        z_st = z_tx.init(z_params)
        ref_st = ref_tx.init(ref_params)
        z_p: Params = z_params
        ref_p = ref_params
        for _ in range(3):
            z_u, z_st = z_tx.update(z_grads, z_st, z_p)
            ref_u, ref_st = ref_tx.update(ref_grads, ref_st, ref_p)
            assert_allclose_optax(
                get_tree_item(z_u, "w"), np.asarray(ref_u["w"]), rtol=1e-4, atol=1e-5
            )
            assert_allclose_optax(
                get_tree_item(z_u, "b"), np.asarray(ref_u["b"]), rtol=1e-4, atol=1e-5
            )
            z_p = zero_optax.apply_updates(z_p, z_u)
            ref_p = optax.apply_updates(ref_p, ref_u)

    ab_wd = zero_optax.adabelief(0.01, weight_decay=0.05)
    with pytest.raises(ValueError, match="weight_decay"):
        ab_wd.update(z_grads, ab_wd.init(z_params), None)
    with pytest.raises(TypeError, match="AdaBeliefState"):
        ab_wd.update(z_grads, EmptyState(), z_params)

    la_cls_tx = zero_optax.Lookahead(
        zero_optax.sgd(0.1), sync_period=2, slow_step_size=0.5
    )
    la_params = zero_optax.LookaheadParams.init_synced(z_params)
    la_st = la_cls_tx.init(la_params)
    assert len(tree_leaves(la_params)) == 4
    u1, la_st = la_cls_tx.update(z_grads, la_st, la_params)
    assert isinstance(u1, zero_optax.LookaheadParams)
    u2, _ = la_cls_tx.update(z_grads, la_st, la_params)
    assert isinstance(u2, zero_optax.LookaheadParams)
    assert isinstance(la_st, _OptStateDataclassBase)
    # Also test lookahead with plain dict Params (using LookaheadState.slow_params) and serialization round-trip
    la_plain_st = la_cls_tx.init(z_params)
    la_plain_u1, la_plain_st = la_cls_tx.update(z_grads, la_plain_st, z_params)
    assert get_tree_item(la_plain_u1, "w").shape == (2,)
    restored_la = opt_state_from_state_dict(
        la_plain_st, opt_state_to_state_dict(la_plain_st)
    )
    assert isinstance(restored_la, zero_optax.LookaheadState)
    la_plain_u2, _ = la_cls_tx.update(z_grads, restored_la, z_params)
    assert get_tree_item(la_plain_u2, "w").shape == (2,)


def test_optax_v029_wave06_newly_merged_apis_and_states() -> None:
    """Test all 29 newly merged Optax `v0.2.9` APIs, state containers, and edge branches for 100% coverage."""
    p_w = np.array([1.5, -0.5], dtype=np.float32)
    p_b = np.array([0.25], dtype=np.float32)
    g_w = np.array([0.3, -0.2], dtype=np.float32)
    g_b = np.array([-0.1], dtype=np.float32)
    z_params: dict[str, PyTree] = {"w": asarray(p_w), "b": asarray(p_b)}
    z_grads: dict[str, PyTree] = {"w": asarray(g_w), "b": asarray(g_b)}
    ref_params = {"w": jnp.array(p_w), "b": jnp.array(p_b)}
    ref_grads = {"w": jnp.array(g_w), "b": jnp.array(g_b)}

    # 1. safe_norm (all orders + zero min_norm), safe_root_mean_squares, safe_increment, safe_int32_increment
    assert float(
        zero_optax.safe_norm(asarray([0.0, 0.0]), 0.5).item()
    ) == pytest.approx(0.5)
    assert float(
        zero_optax.safe_norm(asarray([3.0, -4.0]), 0.1, ord=1).item()
    ) == pytest.approx(7.0)
    assert float(
        zero_optax.safe_norm(asarray([3.0, -4.0]), 0.1, ord="inf").item()
    ) == pytest.approx(4.0)
    assert float(
        zero_optax.safe_norm(asarray([3.0, -4.0]), 0.1, ord=float("inf")).item()
    ) == pytest.approx(4.0)
    assert float(
        zero_optax.safe_norm(asarray([3.0, -4.0]), 0.1, ord="-inf").item()
    ) == pytest.approx(3.0)
    assert float(
        zero_optax.safe_norm(asarray([3.0, -4.0]), 0.1, ord=float("-inf")).item()
    ) == pytest.approx(3.0)
    assert float(
        zero_optax.safe_norm(
            asarray([[3.0, 4.0]]), 0.1, ord=3, axis=-1, keepdims=True
        ).item()
    ) == pytest.approx((27.0 + 64.0) ** (1.0 / 3.0), rel=1e-5)
    assert float(
        zero_optax.safe_root_mean_squares(asarray([0.0, 0.0]), 0.25).item()
    ) == pytest.approx(0.25)
    assert float(
        zero_optax.safe_root_mean_squares(asarray([3.0, 3.0]), 0.25).item()
    ) == pytest.approx(3.0)
    assert int(zero_optax.safe_increment(4).item()) == 5
    assert (
        int(zero_optax.safe_int32_increment(asarray(2147483647, dtype="int32")).item())
        == 2147483647
    )
    assert (
        JaxArray(zero_optax.safe_increment(asarray(10, dtype="int64"))).tolist() == 11
    )
    assert (
        JaxArray(
            zero_optax.safe_increment(asarray(9223372036854775807, dtype="int64"))
        ).tolist()
        == 9223372036854775807
    )
    with pytest.raises(ValueError, match="Cannot safely increment"):
        zero_optax.safe_increment(asarray(True, dtype="bool"))

    # 2. scale_gradient & multi_normal / MultiNormalDiagFromLogScale
    sg_dict = zero_optax.scale_gradient({"a": None, "x": asarray([2.0])}, 0.5)
    assert isinstance(sg_dict, dict) and sg_dict["a"] is None

    def _sg_loss(*args: JaxPyTree, **kwargs: JaxPyTree) -> JaxPyTree:
        """Differentiate `scale_gradient` under `zero_jax.grad`.

        Args:
            *args: Positional `(x,)`.
            **kwargs: Unused keyword arguments.

        Returns:
            Sum of scaled-gradient tensor.
        """
        del kwargs
        scaled_x = zero_optax.scale_gradient(args[0], 0.25)
        assert isinstance(scaled_x, (JaxArray, Tensor))
        return reduce_sum(scaled_x * 2.0)

    sg_grad = zero_jax.grad(_sg_loss)(ensure_jax_array([1.0, 3.0]))
    assert_allclose_optax(sg_grad, np.array([0.5, 0.5], dtype=np.float32))

    mvn = zero_optax.multi_normal(asarray([1.0, -1.0]), asarray([0.0, 0.0]))
    assert isinstance(mvn, zero_optax.MultiNormalDiagFromLogScale)
    assert mvn.log_scale.shape == (2,)
    assert len(mvn.params) == 2
    s_batch = mvn.sample(shape=(3,), key=42)
    assert s_batch.shape == (3, 2)
    lp_vec = mvn.log_prob(asarray([1.0, -1.0]))
    assert lp_vec.shape == ()
    mvn_0d = zero_optax.multi_normal(asarray(0.0), asarray(0.0))
    assert mvn_0d.log_prob(asarray(0.0)).shape == ()

    # 3. stateless_with_tree_map
    stm = zero_optax.stateless_with_tree_map(
        lambda u, p: asarray(u) * 2.0 if p is None else asarray(u) + asarray(p)
    )
    stm_st = stm.init(z_params)
    u_with_p, _ = stm.update(z_grads, stm_st, z_params)
    assert_allclose_optax(get_tree_item(u_with_p, "w"), p_w + g_w)
    u_no_p, _ = stm.update({"w": asarray(g_w), "n": None}, stm_st, None)
    assert_allclose_optax(get_tree_item(u_no_p, "w"), g_w * 2.0)
    assert u_no_p["n"] is None

    # 4. per_example_layer_norm_clip
    empty_grads: dict[str, PyTree] = {"a": None}
    assert zero_optax.per_example_layer_norm_clip(empty_grads, 1.0) == (
        empty_grads,
        empty_grads,
    )
    with pytest.raises(ValueError, match="batch dimension"):
        zero_optax.per_example_layer_norm_clip({"w": asarray(1.0)}, 1.0)
    with pytest.raises(ValueError, match="batch dimension"):
        zero_optax.per_example_layer_norm_clip(
            {"w": asarray([[1.0], [2.0]]), "b": asarray([[1.0]])}, 1.0
        )
    batched_g: dict[str, PyTree] = {
        "w": asarray([[3.0, 4.0], [0.1, 0.2]]),
        "b": asarray([[5.0], [0.1]]),
        "n": None,
    }
    clipped_uni, counts_uni = zero_optax.per_example_layer_norm_clip(
        batched_g, 1.0, uniform=True
    )
    clipped_prop, counts_prop = zero_optax.per_example_layer_norm_clip(
        batched_g, 1.0, uniform=False
    )
    assert get_tree_item(clipped_uni, "w").shape == (2,)
    assert get_tree_item(counts_uni, "w").shape == ()
    assert get_tree_item(clipped_prop, "b").shape == (1,)
    assert isinstance(counts_prop, dict) and counts_prop["n"] is None

    # 5. adadelta, scale_by_adadelta, adan, scale_by_adan vs upstream optax==0.2.9
    for z_tx, ref_tx in (
        (
            zero_optax.adadelta(
                learning_rate=0.5, rho=0.9, eps=1e-6, weight_decay=0.01
            ),
            optax.adadelta(learning_rate=0.5, rho=0.9, eps=1e-6, weight_decay=0.01),
        ),
        (
            zero_optax.adan(learning_rate=0.05, weight_decay=0.01),
            optax.adan(learning_rate=0.05, weight_decay=0.01),
        ),
    ):
        z_st = z_tx.init(z_params)
        ref_st = ref_tx.init(ref_params)
        z_p: Params = z_params
        ref_p = ref_params
        for _ in range(3):
            z_u, z_st = z_tx.update(z_grads, z_st, z_p)
            ref_u, ref_st = ref_tx.update(ref_grads, ref_st, ref_p)
            assert_allclose_optax(
                get_tree_item(z_u, "w"), np.asarray(ref_u["w"]), rtol=1e-4, atol=1e-5
            )
            assert_allclose_optax(
                get_tree_item(z_u, "b"), np.asarray(ref_u["b"]), rtol=1e-4, atol=1e-5
            )
            z_p = zero_optax.apply_updates(z_p, z_u)
            ref_p = optax.apply_updates(ref_p, ref_u)

    s_ad = zero_optax.scale_by_adadelta()
    with pytest.raises(TypeError, match="ScaleByAdaDeltaState"):
        s_ad.update(z_grads, EmptyState())
    none_tree: dict[str, PyTree] = {"n": None}
    u_ad_none, _ = s_ad.update(none_tree, s_ad.init(none_tree))
    assert u_ad_none["n"] is None

    s_adan = zero_optax.scale_by_adan()
    with pytest.raises(TypeError, match="ScaleByAdanState"):
        s_adan.update(z_grads, EmptyState())
    st_adan_none = s_adan.init(none_tree)
    u_adan_none, _ = s_adan.update(none_tree, st_adan_none)
    assert u_adan_none["n"] is None

    # State aliases
    assert zero_optax.NonNegativeParamsState is zero_optax.KeepParamsNonnegativeState
    assert zero_optax.ScaleBySM3State is zero_optax.ScaleBySm3State
    assert zero_optax.MultiTransformState is zero_optax.PartitionState
    assert zero_optax.MaybeUpdateState is zero_optax.ConditionallyTransformState

    # 6. power_iteration and matrix_inverse_pth_root
    sym_mat = asarray([[4.0, 0.0], [0.0, 9.0]], dtype="float32")
    eig_val, eig_vec = zero_optax.power_iteration(
        sym_mat, num_iters=40, error_tolerance=1e-7
    )
    assert float(eig_val.item()) == pytest.approx(9.0, rel=1e-3)
    assert asarray(eig_vec).shape == (2,)
    eig_val_v0, _ = zero_optax.power_iteration(
        sym_mat, v0=asarray([0.0, 1.0]), num_iters=10, error_tolerance=1e-5
    )
    assert float(eig_val_v0.item()) == pytest.approx(9.0, rel=1e-4)
    _, zero_vec = zero_optax.power_iteration(
        lambda v: v, v0=asarray([0.0, 0.0]), num_iters=3
    )
    assert_allclose_optax(asarray(zero_vec), np.array([0.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError, match="v0 must be provided"):
        zero_optax.power_iteration(lambda v: v)

    inv_1x1, err_1x1 = zero_optax.matrix_inverse_pth_root(
        asarray([[16.0]], dtype="float32"), 2
    )
    assert float(inv_1x1.item()) == pytest.approx(0.25, rel=1e-3)
    assert float(err_1x1.item()) == 0.0

    inv_2x2, err_2x2 = zero_optax.matrix_inverse_pth_root(
        sym_mat, 2, num_iters=60, ridge_epsilon=1e-8, error_tolerance=1e-5
    )
    assert_allclose_optax(
        inv_2x2,
        np.array([[0.5, 0.0], [0.0, 1.0 / 3.0]], dtype=np.float32),
        rtol=1e-2,
        atol=1e-3,
    )
    assert float(err_2x2.item()) < 1e-2
    # Odd exponent p=3 exercises binary matrix power odd/even branches and diverge guard
    inv_p3, _ = zero_optax.matrix_inverse_pth_root(
        asarray([[8.0, 0.0], [0.0, 27.0]], dtype="float32"), 3, num_iters=50
    )
    assert_allclose_optax(
        inv_p3,
        np.array([[0.5, 0.0], [0.0, 1.0 / 3.0]], dtype=np.float32),
        rtol=1e-2,
        atol=1e-3,
    )
    # Divergent non-PSD matrix triggers `run_step = False` fallback to `old_mat_h`
    div_h, _ = zero_optax.matrix_inverse_pth_root(
        asarray([[-50.0, 0.0], [0.0, 1.0]], dtype="float32"),
        4,
        num_iters=10,
        ridge_epsilon=0.0,
    )
    assert div_h.shape == (2, 2)

    # 7. apply_every, apply_if_finite, conditionally_mask, conditionally_transform, maybe_update, skip_large_updates
    ae_tx = zero_optax.apply_every(k=2)
    ae_st = ae_tx.init(z_params)
    ae_restored = opt_state_from_state_dict(ae_st, opt_state_to_state_dict(ae_st))
    assert isinstance(ae_restored, zero_optax.ApplyEvery)
    u_ae1, ae_st = ae_tx.update(z_grads, ae_restored)
    assert_allclose_optax(get_tree_item(u_ae1, "w"), np.zeros(2, dtype=np.float32))
    u_ae2, ae_st = ae_tx.update(z_grads, ae_st)
    assert_allclose_optax(get_tree_item(u_ae2, "w"), g_w * 2.0)
    u_ae_none, _ = ae_tx.update(none_tree, ae_tx.init(none_tree))
    assert u_ae_none["n"] is None
    with pytest.raises(TypeError, match="ApplyEvery"):
        ae_tx.update(z_grads, EmptyState())

    aif_tx = zero_optax.apply_if_finite(
        zero_optax.scale(-1.0), max_consecutive_errors=1
    )
    aif_init = aif_tx.init(z_params)
    aif_restored = opt_state_from_state_dict(
        aif_init, opt_state_to_state_dict(aif_init)
    )
    assert isinstance(aif_restored, zero_optax.ApplyIfFiniteState)
    aif_st: zero_optax.ApplyIfFiniteState = aif_restored
    nan_grads: dict[str, PyTree] = {
        "w": asarray([float("nan"), 1.0]),
        "b": asarray([0.0]),
    }
    u_nan1, aif_st = aif_tx.update(nan_grads, aif_st, z_params)
    assert_allclose_optax(get_tree_item(u_nan1, "w"), np.zeros(2, dtype=np.float32))
    assert bool(aif_st.last_finite.item()) is False
    # 2nd consecutive NaN exceeds max_consecutive_errors=1 and accepts update
    u_nan2, aif_st = aif_tx.update(nan_grads, aif_st, z_params)
    assert np.isnan(float(get_tree_item(u_nan2, "w")[0].item()))
    # Finite update resets notfinite_count
    u_fin, aif_st = aif_tx.update(z_grads, aif_st, z_params)
    assert int(aif_st.notfinite_count.item()) == 0
    assert_allclose_optax(get_tree_item(u_fin, "w"), -g_w)
    # Extra-args inner transformation branch
    aif_extra = zero_optax.apply_if_finite(zero_optax.adadelta(0.1), 1)
    _, _ = aif_extra.update(z_grads, aif_extra.init(z_params), z_params)
    with pytest.raises(TypeError, match="ApplyIfFiniteState"):
        aif_tx.update(z_grads, EmptyState())

    cm_tx = zero_optax.conditionally_mask(
        zero_optax.scale(2.0),
        lambda step, **kw: asarray(
            int(step.item()) % 2 == 0 and bool(kw.get("go", True))
        ),
        forward_extra_args=True,
    )
    cm_init = cm_tx.init(z_params)
    cm_restored = opt_state_from_state_dict(cm_init, opt_state_to_state_dict(cm_init))
    assert isinstance(cm_restored, zero_optax.ConditionallyMaskState)
    cm_st: zero_optax.ConditionallyMaskState = cm_restored
    u_cm0, cm_st = cm_tx.update(z_grads, cm_st, z_params, go=True)
    assert_allclose_optax(get_tree_item(u_cm0, "w"), g_w * 2.0)
    u_cm1, cm_st = cm_tx.update(z_grads, cm_st, z_params, go=True)
    assert_allclose_optax(get_tree_item(u_cm1, "w"), np.zeros(2, dtype=np.float32))
    cm_extra = zero_optax.conditionally_mask(
        zero_optax.adadelta(0.1), lambda _step: True
    )
    _, _ = cm_extra.update(z_grads, cm_extra.init(z_params), z_params)
    with pytest.raises(TypeError, match="ConditionallyMaskState"):
        cm_tx.update(z_grads, EmptyState())

    ct_tx = zero_optax.maybe_update(
        zero_optax.scale(3.0), lambda step: int(step.item()) == 0
    )
    ct_init = ct_tx.init(z_params)
    ct_restored = opt_state_from_state_dict(ct_init, opt_state_to_state_dict(ct_init))
    assert isinstance(ct_restored, zero_optax.ConditionallyTransformState)
    ct_st: zero_optax.ConditionallyTransformState = ct_restored
    u_ct0, ct_st = ct_tx.update(z_grads, ct_st, z_params)
    assert_allclose_optax(get_tree_item(u_ct0, "w"), g_w * 3.0)
    u_ct1, ct_st = ct_tx.update(z_grads, ct_st, z_params)
    assert_allclose_optax(get_tree_item(u_ct1, "w"), g_w)
    ct_extra = zero_optax.conditionally_transform(
        zero_optax.adadelta(0.1), lambda _step: True
    )
    _, _ = ct_extra.update(z_grads, ct_extra.init(z_params), z_params)
    with pytest.raises(TypeError, match="ConditionallyTransformState"):
        ct_tx.update(z_grads, EmptyState())

    sk_false, sk_info = zero_optax.skip_large_updates(z_grads, 0, z_params, 100.0)
    assert bool(sk_false.item()) is False
    assert "norm_squared" in sk_info
    sk_true, _ = zero_optax.skip_large_updates(nan_grads, 0, z_params, 100.0)
    assert bool(sk_true.item()) is True

    # 8. WrappedSchedule, WrappedScheduleState, StatefulSchedule
    ws = zero_optax.WrappedSchedule(zero_optax.linear_schedule(1.0, 0.0, 4))
    assert isinstance(ws, zero_optax.StatefulSchedule)
    ws_init = ws.init()
    ws_restored = opt_state_from_state_dict(ws_init, opt_state_to_state_dict(ws_init))
    assert isinstance(ws_restored, zero_optax.WrappedScheduleState)
    ws_st: zero_optax.WrappedScheduleState = ws_restored
    assert float(asarray(ws(ws_st)).item()) == pytest.approx(1.0)
    ws_st2 = ws.update(ws_st)
    assert float(asarray(ws(ws_st2)).item()) == pytest.approx(0.75)
    # Scalar fallback branch in WrappedSchedule.update / __call__
    ws_scalar_st = ws.update(1)
    assert float(asarray(ws(2)).item()) == pytest.approx(0.5)
    assert int(ws_scalar_st.count.item()) == 2
