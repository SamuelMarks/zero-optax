"""Base classes, states, and protocols for zero-optax gradient transformations."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, NamedTuple, Protocol, TypeGuard, TypeVar, Union, overload

from zero_jax import tree_util as jax_tree_util
from zero_jax.numpy import ndarray as JaxArray

from zero_optax._algebra.errors import (
    PyTreeStructureDomainFault,
    raise_optax_domain_error,
)
from zero_optax._tree import (
    _coerce_pytree_child,
    _rebuild_mapping,
    _replace_variable_leaf,
    asarray,
    concrete_shape,
    tree_map,
    tree_zeros_like,
)
from zero_optax._types import (
    Array,
    ArrayLikeProtocol,
    AttrKeyEntry,
    CustomMappingPyTreeProtocol,
    FutureResultProtocol,
    MappableDataclassProtocol,
    MaskedNode,
    NestedScalarList,
    OptStateProtocol,
    Params,
    PyTree,
    Scalar,
    ScalarOrSchedule,
    Schedule,
    SerializedTensorLeaf,
    StateDictTree,
    Tensor,
    TensorLeaf,
    ToListArrayProtocol,
    Updates,
    VariableLeafProtocol,
)

_REGISTERED_OPT_STATE_CLASSES: list[type[_OptStateDataclassBase]] = []


def register_opt_state_pytree(cls: type[_OptStateDataclassBase]) -> None:
    """Register an `_OptStateDataclassBase` subclass with `zero_jax.tree_util.register_pytree_with_keys_class`.

    Args:
        cls: Concrete `_OptStateDataclassBase` class to register.
    """
    if cls not in _REGISTERED_OPT_STATE_CLASSES:
        _REGISTERED_OPT_STATE_CLASSES.append(cls)
    jax_tree_util.register_pytree_with_keys_class(cls)


class _OptStateDataclassBase(Mapping[str, PyTree]):
    """Base class for dataclass-based `OptState` containers providing mapping and PyTree protocols."""

    _fields: tuple[str, ...] = ()

    def __init_subclass__(cls) -> None:
        """Automatically register every `_OptStateDataclassBase` subclass as a custom PyTree node."""
        super().__init_subclass__()
        register_opt_state_pytree(cls)

    def orbax_state_type(self) -> str:
        """Return the canonical checkpoint state type identifier for this optimizer state.

        Returns:
            Class name string of the concrete `OptState` type.
        """
        return type(self).__name__

    @property
    def __orbax_state_type__(self) -> str:
        """Return the canonical Orbax state type identifier for this optimizer state.

        Returns:
            Class name string of the concrete `OptState` type.
        """
        return self.orbax_state_type()

    def _asdict(self) -> dict[str, PyTree]:
        """Return an ordered mapping from field names to their current state values.

        Returns:
            Dictionary mapping field names to state values.
        """
        return {}

    def tree_flatten_with_keys(
        self,
    ) -> tuple[list[tuple[AttrKeyEntry, PyTree]], tuple[str, ...]]:
        """Flatten this optimizer state into `(AttrKeyEntry(field), value)` pairs and field names.

        Returns:
            Tuple of `(key_value_pairs, field_names_tuple)`.
        """
        return (
            [
                (AttrKeyEntry(k), v)
                for k, v in zip(
                    self.chex_mappable_fields(),
                    self.chex_field_values(),
                )
            ],
            self.chex_mappable_fields(),
        )

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[str, ...] | None,
        children: Sequence[PyTree],
    ) -> _OptStateDataclassBase:
        """Reconstruct this optimizer state from `aux_data` and `children`.

        Args:
            aux_data: Field names tuple (unused by `_make`).
            children: Reconstructed child values in field order.

        Returns:
            Reconstructed `_OptStateDataclassBase` instance.
        """
        del aux_data
        return cls._make(list(children))

    def chex_mappable_fields(self) -> tuple[str, ...]:
        """Return the ordered tuple of field names for `zero_chex` PyTree traversal.

        Returns:
            Tuple of field names.
        """
        return self._fields

    def chex_field_values(self) -> tuple[PyTree, ...]:
        """Return the ordered tuple of field values for `zero_chex` PyTree traversal.

        Returns:
            Tuple of field values matching `_fields`.
        """
        as_dict = self._asdict()
        return tuple(as_dict[k] for k in self._fields)

    def __getitem__(self, key: str) -> PyTree:
        """Retrieve a state field value by field name.

        Args:
            key: Field name in `_fields`.

        Returns:
            Value of the requested state field.
        """
        return self._asdict()[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the field names in `_fields`.

        Returns:
            Iterator over field name strings.
        """
        return iter(self._fields)

    def __len__(self) -> int:
        """Return the number of state fields.

        Returns:
            Number of fields in `_fields`.
        """
        return len(self._fields)

    @classmethod
    def _make(cls, iterable: Sequence[PyTree]) -> _OptStateDataclassBase:
        """Construct a new state dataclass instance from a sequence of field values.

        Args:
            iterable: Sequence of field values matching `_fields`.

        Returns:
            Reconstructed `_OptStateDataclassBase` instance.
        """
        del iterable
        return cls()


register_opt_state_pytree(_OptStateDataclassBase)


def _as_count_tensor(val: PyTree) -> Tensor:
    """Coerce a deserialized count field into a `Tensor`.

    Args:
        val: Raw count field value.

    Returns:
        Count `Tensor`.
    """
    if isinstance(val, Tensor):
        return val
    return asarray(
        val
        if isinstance(val, (int, float, bool, ArrayLikeProtocol, ToListArrayProtocol))
        else 0
    )


class EmptyState(NamedTuple):
    """State for stateless gradient transformations."""


class TraceState(NamedTuple):
    """State for momentum/trace accumulation transformations.

    Attributes:
        trace: Rolling momentum trace PyTree matching parameters structure.
    """

    trace: Updates


@dataclass(frozen=True)
class ScaleByScheduleState(_OptStateDataclassBase):
    """State holding the integer step count for schedule-based scaling.

    Attributes:
        count: Current optimization step count Tensor.
    """

    count: Tensor
    _fields: tuple[str, ...] = ("count",)

    def _asdict(self) -> dict[str, PyTree]:
        """Return state fields as an ordered dictionary.

        Returns:
            Dictionary with `'count'`.
        """
        return {"count": self.count}

    @classmethod
    def _make(cls, iterable: Sequence[PyTree]) -> ScaleByScheduleState:
        """Construct `ScaleByScheduleState` from a sequence of field values.

        Args:
            iterable: Sequence containing `(count,)`.

        Returns:
            Reconstructed `ScaleByScheduleState`.
        """
        items = list(iterable)
        return cls(count=_as_count_tensor(items[0]))


class ScaleState(NamedTuple):
    """Empty state for constant step-size scaling transformations."""


OptState = PyTree

StateT_co = TypeVar("StateT_co", bound=OptState, covariant=True)
_UpdatesT = TypeVar("_UpdatesT", bound=Updates)
_LeafT = TypeVar("_LeafT", bound=PyTree)


class TransformInitFn(Protocol[StateT_co]):
    """Protocol for a callable that initializes optimizer state from model parameters."""

    def __call__(self, params: Params) -> StateT_co:
        """Initialize and return the optimizer state for `params`.

        Args:
            params: Model parameters PyTree.

        Returns:
            Initialized optimizer state.
        """
        ...


class _RawTransformUpdateFn(Protocol[StateT_co]):
    """Internal structural protocol for raw `(updates, state, params) -> (updates, new_state)` callables."""

    def __call__(
        self,
        updates: Updates,
        state: OptState,
        params: Params | None = None,
    ) -> tuple[Updates, StateT_co]:
        """Transform gradient `updates` and advance `state`.

        Args:
            updates: Gradient updates PyTree.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.

        Returns:
            A tuple `(transformed_updates, new_state)`.
        """
        ...


class TransformUpdateFn(Protocol[StateT_co]):
    """Protocol for a callable that transforms gradients and updates optimizer state."""

    @overload
    def __call__(
        self,
        updates: dict[str, _LeafT],
        state: OptState,
        params: Params | None = None,
    ) -> tuple[dict[str, _LeafT], StateT_co]:
        """Transform dictionary gradient `updates` preserving leaf type `_LeafT` and advance `state`.

        Args:
            updates: Dictionary gradient updates mapping string keys to `_LeafT`.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.

        Returns:
            A tuple `(transformed_updates, new_state)` preserving `dict[str, _LeafT]`.
        """
        ...

    @overload
    def __call__(
        self,
        updates: _UpdatesT,
        state: OptState,
        params: Params | None = None,
    ) -> tuple[_UpdatesT, StateT_co]:
        """Transform gradient `updates` preserving `_UpdatesT` and advance `state`.

        Args:
            updates: Gradient updates PyTree of type `_UpdatesT`.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.

        Returns:
            A tuple `(transformed_updates, new_state)` preserving `_UpdatesT`.
        """
        ...


class _TypedTransformUpdateWrapper(Generic[StateT_co]):
    """Concrete wrapper adapting a `_RawTransformUpdateFn` to `TransformUpdateFn`."""

    def __init__(
        self,
        fn: TransformUpdateFn[StateT_co] | _RawTransformUpdateFn[StateT_co],
    ) -> None:
        """Initialize wrapper around raw update callable `fn`.

        Args:
            fn: Underlying update callable.
        """
        self._fn: _RawTransformUpdateFn[StateT_co] = fn

    @overload
    def __call__(
        self,
        updates: dict[str, _LeafT],
        state: OptState,
        params: Params | None = None,
    ) -> tuple[dict[str, _LeafT], StateT_co]:
        """Invoke wrapped update function on a `dict[str, _LeafT]` gradient dictionary.

        Args:
            updates: Dictionary gradient updates mapping string keys to `_LeafT`.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.

        Returns:
            A tuple `(transformed_updates, new_state)` preserving `dict[str, _LeafT]`.
        """

    @overload
    def __call__(
        self,
        updates: _UpdatesT,
        state: OptState,
        params: Params | None = None,
    ) -> tuple[_UpdatesT, StateT_co]:
        """Invoke wrapped update function preserving `_UpdatesT`.

        Args:
            updates: Gradient updates PyTree of type `_UpdatesT`.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.

        Returns:
            A tuple `(transformed_updates, new_state)` preserving `_UpdatesT`.
        """

    def __call__(
        self,
        updates: Updates,
        state: OptState,
        params: Params | None = None,
    ) -> tuple[Updates, StateT_co]:
        """Delegate `(updates, state, params)` to `self._fn`.

        Args:
            updates: Gradient updates PyTree.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.

        Returns:
            A tuple `(transformed_updates, new_state)`.
        """
        return self._fn(updates, state, params)


ExtraArgValue = Union[
    PyTree,
    Callable[[Params], Union[Scalar, Tensor]],
    Callable[[Params, float], Union[Scalar, Tensor]],
    Callable[[Params, PyTree], Union[Scalar, Tensor]],
    Callable[[Params, PyTree, PyTree], Union[Scalar, Tensor]],
]


class _RawTransformUpdateExtraArgsFn(Protocol[StateT_co]):
    """Internal structural protocol for raw update functions accepting extra keyword arguments."""

    def __call__(
        self,
        updates: Updates,
        state: OptState,
        params: Params | None = None,
        **extra_args: ExtraArgValue,
    ) -> tuple[Updates, StateT_co]:
        """Transform gradient `updates` with optional extra keyword arguments.

        Args:
            updates: Gradient updates PyTree.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.
            **extra_args: Additional keyword arguments passed to the transformation.

        Returns:
            A tuple `(transformed_updates, new_state)`.
        """
        ...


class TransformUpdateExtraArgsFn(Protocol[StateT_co]):
    """Protocol for an update function accepting extra keyword arguments."""

    @overload
    def __call__(
        self,
        updates: dict[str, _LeafT],
        state: OptState,
        params: Params | None = None,
        **extra_args: ExtraArgValue,
    ) -> tuple[dict[str, _LeafT], StateT_co]:
        """Transform dictionary gradient `updates` with optional extra keyword arguments.

        Args:
            updates: Dictionary gradient updates mapping string keys to `_LeafT`.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.
            **extra_args: Additional keyword arguments passed to the transformation.

        Returns:
            A tuple `(transformed_updates, new_state)` preserving `dict[str, _LeafT]`.
        """
        ...

    @overload
    def __call__(
        self,
        updates: _UpdatesT,
        state: OptState,
        params: Params | None = None,
        **extra_args: ExtraArgValue,
    ) -> tuple[_UpdatesT, StateT_co]:
        """Transform gradient `updates` preserving `_UpdatesT` with optional extra keyword arguments.

        Args:
            updates: Gradient updates PyTree of type `_UpdatesT`.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.
            **extra_args: Additional keyword arguments passed to the transformation.

        Returns:
            A tuple `(transformed_updates, new_state)` preserving `_UpdatesT`.
        """
        ...


class _TypedTransformUpdateExtraWrapper(Generic[StateT_co]):
    """Concrete wrapper adapting a `_RawTransformUpdateExtraArgsFn` to `TransformUpdateExtraArgsFn`."""

    def __init__(
        self,
        fn: TransformUpdateExtraArgsFn[StateT_co]
        | _RawTransformUpdateExtraArgsFn[StateT_co],
    ) -> None:
        """Initialize wrapper around raw extra-args update callable `fn`.

        Args:
            fn: Underlying extra-args update callable.
        """
        self._fn: _RawTransformUpdateExtraArgsFn[StateT_co] = fn

    @overload
    def __call__(
        self,
        updates: dict[str, _LeafT],
        state: OptState,
        params: Params | None = None,
        **extra_args: ExtraArgValue,
    ) -> tuple[dict[str, _LeafT], StateT_co]:
        """Invoke wrapped extra-args update function on a `dict[str, _LeafT]` gradient dictionary.

        Args:
            updates: Dictionary gradient updates mapping string keys to `_LeafT`.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.
            **extra_args: Additional keyword arguments passed to the transformation.

        Returns:
            A tuple `(transformed_updates, new_state)` preserving `dict[str, _LeafT]`.
        """

    @overload
    def __call__(
        self,
        updates: _UpdatesT,
        state: OptState,
        params: Params | None = None,
        **extra_args: ExtraArgValue,
    ) -> tuple[_UpdatesT, StateT_co]:
        """Invoke wrapped extra-args update function preserving `_UpdatesT`.

        Args:
            updates: Gradient updates PyTree of type `_UpdatesT`.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.
            **extra_args: Additional keyword arguments passed to the transformation.

        Returns:
            A tuple `(transformed_updates, new_state)` preserving `_UpdatesT`.
        """

    def __call__(
        self,
        updates: Updates,
        state: OptState,
        params: Params | None = None,
        **extra_args: ExtraArgValue,
    ) -> tuple[Updates, StateT_co]:
        """Delegate `(updates, state, params, **extra_args)` to `self._fn`.

        Args:
            updates: Gradient updates PyTree.
            state: Current optimizer state.
            params: Optional current model parameters PyTree.
            **extra_args: Additional keyword arguments passed to the transformation.

        Returns:
            A tuple `(transformed_updates, new_state)`.
        """
        return self._fn(updates, state, params, **extra_args)


class GradientTransformation(Generic[StateT_co]):
    """A pair of pure functions `(init, update)` implementing a gradient transformation.

    Attributes:
        init: Pure function initializing the optimizer state from parameters.
        update: Pure function transforming updates and advancing the optimizer state.
    """

    init: TransformInitFn[StateT_co]
    update: TransformUpdateFn[StateT_co]
    _fields: tuple[str, ...] = ("init", "update")

    def __init__(
        self,
        init: TransformInitFn[StateT_co],
        update: TransformUpdateFn[StateT_co] | _RawTransformUpdateFn[StateT_co],
        *args: PyTree,
        **kwargs: PyTree,
    ) -> None:
        """Initialize a `GradientTransformation` from `init` and `update` callables.

        Args:
            init: Pure function initializing the optimizer state from parameters.
            update: Pure function transforming updates and advancing the optimizer state.
            *args: Optional extra positional arguments (unused, for NamedTuple signature parity).
            **kwargs: Optional extra keyword arguments (unused, for NamedTuple signature parity).
        """
        del args, kwargs
        self.init = init
        self.update = _TypedTransformUpdateWrapper(update)

    def __iter__(
        self,
    ) -> Iterator[TransformInitFn[StateT_co] | TransformUpdateFn[StateT_co]]:
        """Iterate over `(init, update)` for tuple unpacking compatibility.

        Returns:
            Iterator yielding `init` and `update`.
        """
        yield self.init
        yield self.update


def _is_init_fn(
    fn: TransformUpdateExtraArgsFn[StateT_co]
    | _RawTransformUpdateExtraArgsFn[StateT_co]
    | TransformInitFn[StateT_co]
    | PyTree,
    has_second_callable: bool,
) -> TypeGuard[TransformInitFn[StateT_co]]:
    """Narrow `fn` to `TransformInitFn[StateT_co]` when a second update callable is supplied.

    Args:
        fn: Candidate init callable.
        has_second_callable: Whether a second update callable was provided.

    Returns:
        True if `has_second_callable` and `fn` is callable.
    """
    return has_second_callable and callable(fn)


def _is_update_extra_fn(
    fn: TransformUpdateExtraArgsFn[StateT_co]
    | _RawTransformUpdateExtraArgsFn[StateT_co]
    | TransformInitFn[StateT_co]
    | PyTree,
) -> TypeGuard[_RawTransformUpdateExtraArgsFn[StateT_co]]:
    """Narrow `fn` to `_RawTransformUpdateExtraArgsFn[StateT_co]` when `fn` is callable.

    Args:
        fn: Candidate update callable.

    Returns:
        True if `fn` is callable.
    """
    return callable(fn)


class GradientTransformationExtraArgs(GradientTransformation[StateT_co]):
    """Gradient transformation whose `update` accepts extra keyword arguments.

    Attributes:
        init: Pure function initializing the optimizer state from parameters.
        update: Pure function accepting extra keyword arguments during update.
    """

    init: TransformInitFn[StateT_co]
    update: TransformUpdateExtraArgsFn[StateT_co]
    _fields: tuple[str, ...] = ("init", "update")

    def __init__(
        self,
        update: TransformUpdateExtraArgsFn[StateT_co]
        | _RawTransformUpdateExtraArgsFn[StateT_co]
        | TransformInitFn[StateT_co]
        | None = None,
        *args: TransformUpdateExtraArgsFn[StateT_co]
        | _RawTransformUpdateExtraArgsFn[StateT_co]
        | PyTree,
        **kwargs: TransformUpdateExtraArgsFn[StateT_co]
        | _RawTransformUpdateExtraArgsFn[StateT_co]
        | TransformInitFn[StateT_co]
        | PyTree,
    ) -> None:
        """Initialize a `GradientTransformationExtraArgs` from `(init, update)`.

        Args:
            update: Either `init` (when `update` is passed as the second positional argument in `*args`)
                or `update` when `init` is passed via `**kwargs`.
            *args: Second positional argument `update` callable.
            **kwargs: Optional keyword argument `init` callable.

        Raises:
            TypeError: If both `init` and `update` callables are not provided.
        """
        first_fn: (
            TransformUpdateExtraArgsFn[StateT_co]
            | _RawTransformUpdateExtraArgsFn[StateT_co]
            | TransformInitFn[StateT_co]
            | PyTree
        ) = kwargs.get("init", update)
        second_fn: (
            TransformUpdateExtraArgsFn[StateT_co]
            | _RawTransformUpdateExtraArgsFn[StateT_co]
            | TransformInitFn[StateT_co]
            | PyTree
        ) = (
            args[0]
            if len(args) >= 1
            else (update if "init" in kwargs else kwargs.get("update"))
        )
        if _is_init_fn(first_fn, callable(second_fn)) and _is_update_extra_fn(
            second_fn
        ):
            self.init = first_fn
            self.update = _TypedTransformUpdateExtraWrapper(second_fn)
        else:
            raise TypeError(
                "GradientTransformationExtraArgs requires (init, update) callables."
            )


def identity() -> GradientTransformation[EmptyState]:
    """Stateless identity transformation that leaves gradient updates unchanged.

    Returns:
        A `GradientTransformation` that returns updates unmodified.
    """

    def init_fn(params: Params) -> EmptyState:
        """Initialize empty state for identity transformation.

        Args:
            params: Model parameters PyTree (unused).

        Returns:
            An `EmptyState` instance.
        """
        del params
        return EmptyState()

    def update_fn(
        updates: Updates,
        state: OptState,
        params: Params | None = None,
    ) -> tuple[Updates, EmptyState]:
        """Return `updates` unchanged with an empty state.

        Args:
            updates: Gradient updates PyTree.
            state: Current optimizer state.
            params: Optional model parameters PyTree.

        Returns:
            Tuple of `(updates, EmptyState())`.
        """
        del state, params
        return updates, EmptyState()

    return GradientTransformation(init_fn, update_fn)


def set_to_zero() -> GradientTransformation[EmptyState]:
    """Stateless transformation that sets all gradient updates to zero.

    Returns:
        A `GradientTransformation` that zeroes out all updates.
    """

    def init_fn(params: Params) -> EmptyState:
        """Initialize empty state for set_to_zero transformation.

        Args:
            params: Model parameters PyTree (unused).

        Returns:
            An `EmptyState` instance.
        """
        del params
        return EmptyState()

    def update_fn(
        updates: Updates,
        state: OptState,
        params: Params | None = None,
    ) -> tuple[Updates, EmptyState]:
        """Replace all leaves in `updates` with zeros of matching shape and dtype.

        Args:
            updates: Gradient updates PyTree.
            state: Current optimizer state.
            params: Optional model parameters PyTree.

        Returns:
            Tuple of `(zero_updates, EmptyState())`.
        """
        del state, params
        return tree_zeros_like(updates), EmptyState()

    return GradientTransformation(init_fn, update_fn)


def stateless(
    f: Callable[[Updates, Params | None], Updates],
) -> GradientTransformation[EmptyState]:
    """Create a stateless `GradientTransformation` from an update-like function `f(updates, params)`.

    Args:
        f: Pure callable taking `(updates, params)` and returning transformed `updates`.

    Returns:
        A stateless `GradientTransformation` wrapping `f`.
    """

    def init_fn(params: Params) -> EmptyState:
        """Initialize empty state for `stateless`.

        Args:
            params: Model parameters PyTree (unused).

        Returns:
            Initialized `EmptyState`.
        """
        del params
        return EmptyState()

    def update_fn(
        updates: Updates,
        state: OptState,
        params: Params | None = None,
    ) -> tuple[Updates, EmptyState]:
        """Apply `f(updates, params)` and return `EmptyState()`.

        Args:
            updates: Gradient updates PyTree.
            state: Current optimizer state.
            params: Optional model parameters PyTree.

        Returns:
            Tuple of `(f(updates, params), EmptyState())`.
        """
        del state
        return f(updates, params), EmptyState()

    return GradientTransformation(init_fn, update_fn)


def stateless_with_tree_map(
    f: Callable[[TensorLeaf, TensorLeaf], TensorLeaf],
) -> GradientTransformation[EmptyState]:
    """Create a stateless `GradientTransformation` mapping a leaf function `f(update_leaf, param_leaf)` over trees.

    Args:
        f: Leaf-level function taking `(update_leaf, param_leaf_or_none)` and returning a transformed leaf.

    Returns:
        A stateless `GradientTransformation` applying `f` across all PyTree leaves.
    """

    def _wrapped(updates: Updates, params: Params | None) -> Updates:
        """Map `f` across `(updates, params)` or `(updates, None)` leaves.

        Args:
            updates: Gradient updates PyTree.
            params: Optional model parameters PyTree.

        Returns:
            Transformed updates PyTree.
        """
        if params is not None:
            return tree_map(f, updates, params)

        def _unary(u: TensorLeaf) -> TensorLeaf:
            """Apply `f(u, None)` when `u` is non-None.

            Args:
                u: Update leaf.

            Returns:
                Transformed update leaf.
            """
            return None if u is None else f(u, None)

        return tree_map(_unary, updates)

    return stateless(_wrapped)


def _tensor_to_nested_list(t: Tensor) -> NestedScalarList:
    """Convert a `Tensor` into a nested Python list or scalar matching `t.shape`.

    Args:
        t: Input `Tensor`.

    Returns:
        Scalar (if 0-D) or nested list of scalars matching `t.shape`.
    """
    if t.ndim == 0:
        raw_scalar = t.item()
        dt_name = t.dtype.value
        if dt_name == "bool":
            return bool(raw_scalar)
        if "int" in dt_name:
            return int(raw_scalar)
        return float(raw_scalar)
    return [_tensor_to_nested_list(sub) for sub in t]


def _tensor_to_serialized_array(t: Tensor) -> SerializedTensorLeaf:
    """Convert a `Tensor` into an immutable `SerializedTensorLeaf`.

    Args:
        t: Input `Tensor`.

    Returns:
        `SerializedTensorLeaf` with nested data, shape, and canonical dtype name.
    """
    dt_str = str(t.dtype)
    clean_dt = dt_str[6:] if dt_str.startswith("DType.") else dt_str
    return SerializedTensorLeaf(
        data=_tensor_to_nested_list(t), shape=concrete_shape(t), dtype=clean_dt
    )


def opt_state_to_state_dict(state: OptState) -> StateDictTree:
    """Convert an `OptState` container hierarchy into a serializable dictionary/tuple PyTree.

    Args:
        state: Optimizer state (`OptStateProtocol`, tuple, list, mapping, or leaf).

    Returns:
        Pure dictionary/tuple/array PyTree suitable for checkpoint serialization.
    """
    if isinstance(state, MaskedNode):
        return {"__orbax_state_type__": state.orbax_state_type()}
    if isinstance(state, MappableDataclassProtocol) and not isinstance(
        state, _OptStateDataclassBase
    ):
        return {
            k: opt_state_to_state_dict(_coerce_pytree_child(v))
            for k, v in zip(state.chex_mappable_fields(), state.chex_field_values())
        }
    if isinstance(state, OptStateProtocol):
        raw_map = state._asdict()
        return {k: opt_state_to_state_dict(raw_map[k]) for k in state._fields}
    if isinstance(state, (Mapping, CustomMappingPyTreeProtocol)):
        return {
            str(k): opt_state_to_state_dict(_coerce_pytree_child(state[k]))
            for k in state
        }
    if isinstance(state, tuple):
        return tuple(opt_state_to_state_dict(item) for item in state)
    if isinstance(state, list):
        return [opt_state_to_state_dict(item) for item in state]
    if isinstance(state, VariableLeafProtocol):
        return opt_state_to_state_dict(asarray(state.value))
    if isinstance(state, SerializedTensorLeaf):
        return state
    if isinstance(state, Tensor):
        return _tensor_to_serialized_array(state)
    if isinstance(state, (int, float, bool, type(None))):
        return state
    return _tensor_to_serialized_array(asarray(state))


def _unwrap_orbax_state_dict(
    state_dict: PyTree | StateDictTree | FutureResultProtocol,
) -> PyTree:
    """Normalize a restored checkpoint payload or `FutureResultProtocol` into a `zero-optax` `PyTree`.

    Args:
        state_dict: Restored checkpoint payload or future object.

    Returns:
        Normalized `zero-optax` `PyTree`.
    """
    raw = (
        state_dict.result()
        if isinstance(state_dict, FutureResultProtocol)
        else state_dict
    )
    if isinstance(raw, MaskedNode):
        return raw
    if isinstance(raw, OptStateProtocol):
        return raw._asdict()
    if isinstance(
        raw,
        (
            Tensor,
            SerializedTensorLeaf,
            float,
            int,
            bool,
            type(None),
            ArrayLikeProtocol,
            ToListArrayProtocol,
            VariableLeafProtocol,
            CustomMappingPyTreeProtocol,
        ),
    ) and not isinstance(raw, dict):
        return raw
    if isinstance(raw, Mapping):
        if raw.get("__orbax_state_type__") == "MaskedNode":
            return MaskedNode()
        return {str(k): _unwrap_orbax_state_dict(v) for k, v in raw.items()}
    if isinstance(raw, tuple):
        return tuple(_unwrap_orbax_state_dict(item) for item in raw)
    if isinstance(raw, list):
        return [_unwrap_orbax_state_dict(item) for item in raw]
    return None


def opt_state_from_state_dict(
    template: OptState,
    state_dict: PyTree | StateDictTree | FutureResultProtocol,
) -> OptState:
    """Reconstruct a strongly-typed `OptState` from a serialized `state_dict` using `template`.

    Args:
        template: Reference `OptState` structure (e.g., from `tx.init(params)`).
        state_dict: Deserialized PyTree dictionary, tuple, or future from `opt_state_to_state_dict`.

    Returns:
        Reconstructed `OptState` matching the exact classes and leaf types of `template`.

    Raises:
        TypeError: If `state_dict` container structure is incompatible with `template`.
    """
    if isinstance(template, MaskedNode):
        return MaskedNode()
    norm_dict = _unwrap_orbax_state_dict(state_dict)
    if isinstance(template, OptStateProtocol):
        template_map = template._asdict()
        if isinstance(norm_dict, (Mapping, CustomMappingPyTreeProtocol)):
            reconstructed = [
                opt_state_from_state_dict(
                    template_map[k], _coerce_pytree_child(norm_dict[k])
                )
                for k in template._fields
            ]
            return template._make(reconstructed)
        if isinstance(norm_dict, (tuple, list)):
            reconstructed = [
                opt_state_from_state_dict(template_map[k], val)
                for k, val in zip(template._fields, norm_dict)
            ]
            return template._make(reconstructed)
        raise_optax_domain_error(
            PyTreeStructureDomainFault(
                context="opt_state_from_state_dict",
                detail=f"Cannot restore {type(template).__name__} from {type(norm_dict).__name__}.",
                is_type_error=True,
            )
        )
    if isinstance(template, (Mapping, CustomMappingPyTreeProtocol)) and isinstance(
        norm_dict, (Mapping, CustomMappingPyTreeProtocol)
    ):
        mapped: dict[str, PyTree] = {
            str(k): opt_state_from_state_dict(
                _coerce_pytree_child(template[k]),
                _coerce_pytree_child(norm_dict[k]),
            )
            for k in template
        }
        return _rebuild_mapping(template, mapped)
    if isinstance(template, tuple) and isinstance(norm_dict, (tuple, list)):
        return tuple(
            opt_state_from_state_dict(t_item, s_item)
            for t_item, s_item in zip(template, norm_dict)
        )
    if isinstance(template, list) and isinstance(norm_dict, (tuple, list)):
        return [
            opt_state_from_state_dict(t_item, s_item)
            for t_item, s_item in zip(template, norm_dict)
        ]
    if isinstance(template, VariableLeafProtocol):
        inner_state: PyTree = (
            asarray(norm_dict.value)
            if isinstance(norm_dict, VariableLeafProtocol)
            else norm_dict
        )
        restored_val = opt_state_from_state_dict(asarray(template.value), inner_state)
        return _replace_variable_leaf(template, restored_val)
    if isinstance(template, (Tensor, JaxArray)) and isinstance(
        norm_dict,
        (
            Tensor,
            JaxArray,
            SerializedTensorLeaf,
            int,
            float,
            bool,
            ArrayLikeProtocol,
            ToListArrayProtocol,
        ),
    ):
        coerced = asarray(norm_dict, dtype=template.dtype)
        return (
            JaxArray.from_compiler_tensor(coerced)
            if isinstance(template, JaxArray)
            else coerced
        )
    return norm_dict


def register_all_opt_states() -> None:
    """Register `_OptStateDataclassBase` and all concrete `OptState` subclasses in `zero_jax` and `zero_chex`."""
    for cls in list(_REGISTERED_OPT_STATE_CLASSES):
        register_opt_state_pytree(cls)


__all__ = [
    "Array",
    "EmptyState",
    "GradientTransformation",
    "GradientTransformationExtraArgs",
    "OptState",
    "Params",
    "PyTree",
    "ScalarOrSchedule",
    "ScaleByScheduleState",
    "ScaleState",
    "Schedule",
    "TraceState",
    "TransformInitFn",
    "TransformUpdateExtraArgsFn",
    "TransformUpdateFn",
    "Updates",
    "_OptStateDataclassBase",
    "_as_count_tensor",
    "identity",
    "opt_state_from_state_dict",
    "opt_state_to_state_dict",
    "register_all_opt_states",
    "register_opt_state_pytree",
    "set_to_zero",
    "stateless",
    "stateless_with_tree_map",
]
