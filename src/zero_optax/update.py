"""Parameter update, gradient scaling, multivariate normal, and norm utilities."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TypeVar, overload

import zero_chex
from zero_chex.types import PyTree as ChexPyTree
from zero_jax import lax as jax_lax
from zero_jax.numpy import ndarray as JaxArray

from zero_optax._tree import (
    _coerce_pytree_child,
    asarray,
    concrete_shape,
    exp,
    reduce_sum,
    safe_increment,
    safe_int32_increment,
    safe_norm,
    safe_root_mean_squares,
    tree_l2_norm,
    tree_map,
    where,
)
from zero_optax._types import (
    ArrayLike,
    CustomMappingPyTreeProtocol,
    MappableDataclassProtocol,
    MaskedNode,
    Params,
    PyTree,
    Tensor,
    TensorLeaf,
    Updates,
)
from zero_optax.tree_utils._random import (
    RngKeyLike,
    _default_normal_sampler,
    _extract_seed_int,
    _split_seed_to_keys,
)


def _to_chex_struct_tree(tree: PyTree) -> ChexPyTree:
    """Project a `zero_optax` `PyTree` onto an isomorphic `zero_chex.types.PyTree` for structural assertion.

    Args:
        tree: Input `zero_optax` parameter or update PyTree.

    Returns:
        Structurally equivalent `ChexPyTree` preserving container keys, field order, and leaf positions.
    """
    if isinstance(tree, MaskedNode):
        return ()
    if isinstance(tree, MappableDataclassProtocol):
        return {
            fname: _to_chex_struct_tree(_coerce_pytree_child(fval))
            for fname, fval in zip(
                tree.chex_mappable_fields(), tree.chex_field_values()
            )
        }
    if isinstance(tree, (Mapping, CustomMappingPyTreeProtocol)):
        return {
            str(k): _to_chex_struct_tree(_coerce_pytree_child(tree[k])) for k in tree
        }
    if isinstance(tree, tuple):
        return tuple(_to_chex_struct_tree(item) for item in tree)
    if isinstance(tree, list):
        return [_to_chex_struct_tree(item) for item in tree]
    if tree is None:
        return None
    return 0


_ParamsT = TypeVar("_ParamsT", bound=Params)
_LeafT = TypeVar("_LeafT", bound=PyTree)


@overload
def apply_updates(params: dict[str, _LeafT], updates: Updates) -> dict[str, _LeafT]:
    """Apply gradient updates to a `dict[str, _LeafT]` parameter dictionary preserving leaf type `_LeafT`.

    Args:
        params: Current dictionary model parameters mapping string keys to `_LeafT`.
        updates: Transformed gradient updates matching `params`.

    Returns:
        Updated `dict[str, _LeafT]` parameter dictionary.
    """


@overload
def apply_updates(params: _ParamsT, updates: Updates) -> _ParamsT:
    """Apply gradient updates preserving exact parameter PyTree type `_ParamsT`.

    Args:
        params: Current model parameters PyTree.
        updates: Transformed gradient updates PyTree matching `params`.

    Returns:
        Updated parameters PyTree matching `_ParamsT`.
    """


def apply_updates(params: Params, updates: Updates) -> Params:
    """Apply gradient updates to parameters by element-wise addition.

    Args:
        params: Current model parameters PyTree.
        updates: Transformed gradient updates PyTree matching `params`.

    Returns:
        Updated parameters PyTree `params + updates`.
    """
    zero_chex.assert_trees_all_equal_structs(
        _to_chex_struct_tree(params), _to_chex_struct_tree(updates)
    )

    def _add_leaf(p: TensorLeaf, u: TensorLeaf) -> TensorLeaf:
        """Add update leaf `u` to parameter leaf `p`.

        Args:
            p: Parameter leaf.
            u: Update leaf.

        Returns:
            Sum `p + u` preserving `JaxArray` leaves when `p` is a `JaxArray`, or `p` if either is None.
        """
        if p is None or u is None:
            return p
        summed = asarray(p) + asarray(u)
        return (
            JaxArray.from_compiler_tensor(summed) if isinstance(p, JaxArray) else summed
        )

    return tree_map(_add_leaf, params, updates)


def incremental_update(
    new_tensors: Params,
    old_tensors: Params,
    step_size: float | Tensor,
) -> Params:
    """Incrementally update parameters via Polyak / exponential moving average.

    Computes `step_size * new_tensors + (1.0 - step_size) * old_tensors`.

    Args:
        new_tensors: New target parameter PyTree.
        old_tensors: Old slow-moving parameter PyTree.
        step_size: Interpolation factor in `[0, 1]`.

    Returns:
        Interpolated parameter PyTree.
    """
    zero_chex.assert_trees_all_equal_structs(
        _to_chex_struct_tree(new_tensors), _to_chex_struct_tree(old_tensors)
    )

    def _interp_leaf(new_v: TensorLeaf, old_v: TensorLeaf) -> TensorLeaf:
        """Interpolate between `new_v` and `old_v`.

        Args:
            new_v: New tensor leaf.
            old_v: Old tensor leaf.

        Returns:
            Interpolated Tensor leaf.
        """
        if new_v is None or old_v is None:
            return new_v
        return asarray(step_size) * asarray(new_v) + (
            1.0 - asarray(step_size)
        ) * asarray(old_v)

    return tree_map(_interp_leaf, new_tensors, old_tensors)


def periodic_update(
    new_tensors: Params,
    old_tensors: Params,
    steps: int | Tensor,
    update_period: int,
) -> Params:
    """Periodically replace `old_tensors` with `new_tensors` every `update_period` steps.

    Args:
        new_tensors: Latest parameter PyTree.
        old_tensors: Target parameter PyTree updated periodically.
        steps: Current integer step counter.
        update_period: Period (in steps) at which to synchronize parameters.

    Returns:
        `new_tensors` when `steps % update_period == 0`, otherwise `old_tensors`.
    """
    zero_chex.assert_trees_all_equal_structs(
        _to_chex_struct_tree(new_tensors), _to_chex_struct_tree(old_tensors)
    )
    should_update = (asarray(steps) % update_period) == 0

    def _select_leaf(new_v: TensorLeaf, old_v: TensorLeaf) -> TensorLeaf:
        """Select `new_v` or `old_v` based on `should_update`.

        Args:
            new_v: New tensor leaf.
            old_v: Old tensor leaf.

        Returns:
            Selected Tensor leaf.
        """
        if new_v is None or old_v is None:
            return new_v
        return where(should_update, asarray(new_v), asarray(old_v))

    return tree_map(_select_leaf, new_tensors, old_tensors)


def global_norm(updates: PyTree) -> Tensor:
    """Compute the global L2 norm across all leaves in a PyTree.

    Args:
        updates: Input PyTree of tensors.

    Returns:
        Scalar Tensor holding the global L2 norm.
    """
    return tree_l2_norm(updates, squared=False)


def scale_gradient(inputs: PyTree, scale: float | Tensor) -> PyTree:
    """Identity in the forward pass while multiplying backward VJP gradients by `scale`.

    Args:
        inputs: Input tensor or PyTree of tensors.
        scale: Scalar factor multiplying gradients on the backward pass.

    Returns:
        PyTree equal to `inputs` in the forward pass with backward gradient scaled by `scale`.
    """
    scale_t = asarray(scale)

    def _scale_grad_leaf(x: TensorLeaf) -> TensorLeaf:
        """Apply forward-identity / backward-scaled VJP `s * x + stop_gradient(x - s * x)` to `x`.

        Args:
            x: Input leaf tensor or scalar.

        Returns:
            Leaf tensor with scaled backward gradient.
        """
        if x is None:
            return None
        x_j = (
            x if isinstance(x, JaxArray) else JaxArray.from_compiler_tensor(asarray(x))
        )
        s_j = JaxArray.from_compiler_tensor(scale_t)
        stopped_j = jax_lax.stop_gradient(x_j)
        out_j = stopped_j + (x_j - stopped_j) * s_j
        return out_j if isinstance(x, JaxArray) else asarray(out_j)

    return tree_map(_scale_grad_leaf, inputs)


class MultiNormalDiagFromLogScale:
    """Diagonal multivariate normal distribution parameterized by `(loc, log_scale)`."""

    _mean: Tensor
    _log_scale: Tensor
    _scale: Tensor
    _param_shape: tuple[int, ...]

    def __init__(self, loc: ArrayLike, log_scale: ArrayLike) -> None:
        """Initialize `MultiNormalDiagFromLogScale`.

        Args:
            loc: Mean vector or tensor.
            log_scale: Element-wise log standard deviation tensor.
        """
        self._mean = asarray(loc)
        self._log_scale = asarray(log_scale)
        self._scale = exp(self._log_scale)
        bcast = self._mean + self._scale * 0.0
        self._param_shape = concrete_shape(bcast)

    @property
    def log_scale(self) -> Tensor:
        """Return the `log_scale` parameter tensor.

        Returns:
            Element-wise log standard deviation Tensor.
        """
        return self._log_scale

    @property
    def params(self) -> list[Tensor]:
        """Return `[loc, log_scale]` parameter tensors.

        Returns:
            Two-element list `[mean, log_scale]`.
        """
        return [self._mean, self._log_scale]

    def sample(
        self,
        shape: Sequence[int] = (),
        key: RngKeyLike = 0,
    ) -> Tensor:
        """Draw deterministic normal samples of shape `tuple(shape) + param_shape`.

        Args:
            shape: Leading sample batch shape.
            key: PRNG key or integer seed.

        Returns:
            Sampled `Tensor` of shape `tuple(shape) + param_shape`.
        """
        sample_shape = tuple(int(d) for d in shape) + self._param_shape
        seed_int = _extract_seed_int(key)
        key_t = _split_seed_to_keys(seed_int, 1)[0]
        z = _default_normal_sampler(key_t, sample_shape, self._mean.dtype.value)
        return z * self._scale + self._mean

    def log_prob(self, x: ArrayLike) -> Tensor:
        """Evaluate the log probability density of `x` summed over parameter axes.

        Args:
            x: Evaluation point(s) broadcastable with `param_shape`.

        Returns:
            Log probability Tensor summed across the trailing `len(param_shape)` axes.
        """
        x_t = asarray(x)
        diff = (x_t - self._mean) / self._scale
        log_2pi = math.log(2.0 * math.pi)
        elem_lp = -0.5 * (diff * diff + log_2pi) - self._log_scale
        rank = len(self._param_shape)
        if rank == 0:
            return elem_lp
        axes = tuple(-(i + 1) for i in range(rank))
        return reduce_sum(elem_lp, axis=axes)


def multi_normal(
    loc: ArrayLike,
    log_scale: ArrayLike,
) -> MultiNormalDiagFromLogScale:
    """Construct a diagonal multivariate normal distribution from `loc` and `log_scale`.

    Args:
        loc: Mean vector or tensor.
        log_scale: Element-wise log standard deviation tensor.

    Returns:
        `MultiNormalDiagFromLogScale` distribution object.
    """
    return MultiNormalDiagFromLogScale(loc=loc, log_scale=log_scale)


__all__ = [
    "MultiNormalDiagFromLogScale",
    "apply_updates",
    "global_norm",
    "incremental_update",
    "multi_normal",
    "periodic_update",
    "safe_increment",
    "safe_int32_increment",
    "safe_norm",
    "safe_root_mean_squares",
    "scale_gradient",
]
