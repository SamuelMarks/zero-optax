"""Wave 3F tests for JaxArray leaf preservation, type-preserving updates, and idempotent VJP hygiene."""

from __future__ import annotations

import zero_jax.numpy as jnp
from ml_switcheroo_compiler.transforms.autodiff import (
    _VJP_REGISTRY,
    UnconnectedGradients,
)
from ml_switcheroo_ir import LogicalGraph, LogicalNode

import zero_optax
from zero_optax._tree import _bind_vjp_witness


def test_jax_array_leaf_and_static_type_preservation_across_optimizers() -> None:
    """Verify `sgd`, `adam`, `adamw`, and `apply_updates` preserve `jnp.ndarray` leaves and static types."""
    single_param: jnp.ndarray = jnp.array([1.0, -2.0], dtype="float32")
    single_grad: jnp.ndarray = jnp.array([0.25, -0.5], dtype="float32")

    sgd_tx = zero_optax.sgd(learning_rate=0.1, momentum=0.9)
    sgd_state = sgd_tx.init(single_param)
    single_upd, sgd_state = sgd_tx.update(single_grad, sgd_state, single_param)
    updated_single: jnp.ndarray = zero_optax.apply_updates(single_param, single_upd)
    assert isinstance(single_upd, jnp.ndarray)
    assert isinstance(updated_single, jnp.ndarray)
    assert updated_single.shape == (2,)

    params: dict[str, jnp.ndarray] = {
        "w1": jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"),
        "b1": jnp.array([0.5, -0.5], dtype="float32"),
    }
    grads: dict[str, jnp.ndarray] = {
        "w1": jnp.array([[0.1, -0.1], [0.2, -0.2]], dtype="float32"),
        "b1": jnp.array([0.05, -0.05], dtype="float32"),
    }

    for tx in (
        zero_optax.sgd(learning_rate=1e-2, momentum=0.8),
        zero_optax.adam(learning_rate=1e-3),
        zero_optax.adamw(learning_rate=1e-3, weight_decay=1e-2),
    ):
        opt_state = tx.init(params)
        upd, next_state = tx.update(grads, opt_state, params)
        new_params: dict[str, jnp.ndarray] = zero_optax.apply_updates(params, upd)
        assert isinstance(upd["w1"], jnp.ndarray)
        assert isinstance(upd["b1"], jnp.ndarray)
        assert isinstance(new_params["w1"], jnp.ndarray)
        assert isinstance(new_params["b1"], jnp.ndarray)

        # Verify opt_state_to_state_dict -> opt_state_from_state_dict preserves JaxArray state leaves
        serialized = zero_optax.opt_state_to_state_dict(next_state)
        restored = zero_optax.opt_state_from_state_dict(opt_state, serialized)
        upd2, _ = tx.update(grads, restored, new_params)
        assert isinstance(upd2["w1"], jnp.ndarray)

    # Extra-args gradient transformation preserves JaxArray leaves and static dict type
    def _extra_init(params: zero_optax.Params) -> zero_optax.EmptyState:
        """Initialize empty state for extra-args scaling test.

        Args:
            params: Parameters PyTree.

        Returns:
            Initialized `EmptyState`.
        """
        del params
        return zero_optax.EmptyState()

    def _extra_update(
        updates: zero_optax.Updates,
        state: zero_optax.OptState,
        params: zero_optax.Params | None = None,
        **extra_args: zero_optax.base.ExtraArgValue,
    ) -> tuple[zero_optax.Updates, zero_optax.EmptyState]:
        """Scale updates using an extra keyword scalar factor.

        Args:
            updates: Gradient updates PyTree.
            state: Current optimizer state.
            params: Optional model parameters PyTree.
            **extra_args: Extra keyword arguments containing optional `factor`.

        Returns:
            Tuple of `(scaled_updates, EmptyState())`.
        """
        del state, params
        raw_factor = extra_args.get("factor", 1.0)
        factor = float(raw_factor) if isinstance(raw_factor, (int, float)) else 1.0
        return zero_optax.tree_utils.tree_scale(
            factor, updates
        ), zero_optax.EmptyState()

    extra_tx: zero_optax.GradientTransformationExtraArgs[zero_optax.EmptyState] = (
        zero_optax.GradientTransformationExtraArgs(_extra_init, _extra_update)
    )
    extra_state = extra_tx.init(params)
    extra_upd, _ = extra_tx.update(grads, extra_state, params, factor=-0.5)
    assert isinstance(extra_upd["w1"], jnp.ndarray)
    assert isinstance(extra_upd["b1"], jnp.ndarray)


def test_idempotent_vjp_witness_registration_preserves_existing_compiler_vjps() -> None:
    """Verify `_bind_vjp_witness` never overwrites existing `_VJP_REGISTRY` entries."""

    def _dummy_vjp(
        graph: LogicalGraph,
        node: LogicalNode,
        cotangent: str,
    ) -> tuple[UnconnectedGradients, ...]:
        """Return disconnected zero adjoints for test verification.

        Args:
            graph: Active backward IR graph.
            node: Forward logical node.
            cotangent: Incoming cotangent node ID.

        Returns:
            Tuple of `UnconnectedGradients.ZERO` matching `node.inputs`.
        """
        del graph, cotangent
        return tuple(UnconnectedGradients.ZERO for _ in node.inputs)

    existing_add = _VJP_REGISTRY["Add"]
    _bind_vjp_witness("Add", _dummy_vjp)
    assert _VJP_REGISTRY["Add"] is existing_add

    fresh_op = "ZeroOptaxIdempotentTestCustomOp"
    _VJP_REGISTRY.pop(fresh_op, None)
    try:
        _bind_vjp_witness(fresh_op, _dummy_vjp)
        assert _VJP_REGISTRY[fresh_op] is _dummy_vjp
    finally:
        _VJP_REGISTRY.pop(fresh_op, None)
