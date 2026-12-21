"""Strict type aliases, frozen serialization leaves, and structural protocols for zero-optax."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Sized
from dataclasses import dataclass
from typing import NamedTuple, Protocol, TypeAlias, TypeGuard, Union, runtime_checkable

from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_types import (
    SCALAR_TANGENT_EQ,
    SCALAR_TANGENT_MONOID,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    PyTreeNodeTypeclass,
    ScalarTangentElem,
    SpatialLayout,
    StateParadigm,
    SymNode,
    TangentKind,
    TreeDef,
)
from ml_switcheroo_types import DType as Tier0DType
from ml_switcheroo_types import DTypeLikeProtocol as Tier0DTypeLikeProtocol
from ml_switcheroo_types import parse_dtype_result as parse_tier0_dtype_result
from typing_extensions import TypeIs
from zero_jax._types import ArrayLikeSpec as JaxArrayLikeSpec
from zero_jax.numpy import ndarray as JaxArray

IrDType = Tier0DType


@dataclass(frozen=True, slots=True)
class AttrKeyEntry:
    """Typed key-path entry representing a named attribute or state field.

    Attributes:
        name: Attribute or field name string.
    """

    name: str


@dataclass(frozen=True, slots=True)
class DictKeyEntry:
    """Typed key-path entry representing a mapping key lookup.

    Attributes:
        key: Mapping key string or integer.
    """

    key: str | int


@dataclass(frozen=True, slots=True)
class SequenceKeyEntry:
    """Typed key-path entry representing a positional sequence index.

    Attributes:
        idx: Zero-based integer sequence index.
    """

    idx: int


@dataclass(frozen=True, slots=True)
class FlattenedIndexKeyEntry:
    """Typed key-path entry representing a flattened custom PyTree leaf index.

    Attributes:
        key: Zero-based integer flattened leaf index.
    """

    key: int


class MaskedNode(NamedTuple):
    """Sentinel node replacing masked-out (`False`) leaves inside `masked` states."""

    def orbax_state_type(self) -> str:
        """Return the canonical checkpoint state type identifier for `MaskedNode`.

        Returns:
            Class name string `'MaskedNode'`.
        """
        return "MaskedNode"

    @property
    def __orbax_state_type__(self) -> str:
        """Return the canonical Orbax state type identifier for `MaskedNode`.

        Returns:
            Class name string `'MaskedNode'`.
        """
        return self.orbax_state_type()


NestedScalarList: TypeAlias = Union[
    int,
    float,
    bool,
    list["NestedScalarList"],
]


@dataclass(frozen=True, slots=True)
class SerializedTensorLeaf:
    """Immutable array value leaf satisfying `ArrayProtocol`, `ToListProtocol`, and `BytesSerializableProtocol`.

    Attributes:
        data: Nested Python list or scalar value representing the tensor payload.
        shape: Tuple of non-negative integer dimensions.
        dtype: Canonical element dtype name (e.g. `'float32'`, `'int32'`).
    """

    data: NestedScalarList
    shape: tuple[int, ...]
    dtype: str = "float32"

    @property
    def ndim(self) -> int:
        """Return the number of dimensions of the serialized tensor.

        Returns:
            Tensor rank `len(self.shape)`.
        """
        return len(self.shape)

    @property
    def size(self) -> int:
        """Return the total number of scalar elements in the serialized tensor.

        Returns:
            Product of all dimensions in `self.shape`.
        """
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def tolist(self) -> NestedScalarList:
        """Return the nested list or scalar representation of the tensor data.

        Returns:
            Nested Python list or scalar payload.
        """
        return self.data

    def tobytes(self) -> bytes:
        """Encode the serialized tensor metadata and payload deterministically as UTF-8 JSON bytes.

        Returns:
            Deterministic UTF-8 byte payload.
        """
        payload = {
            "data": self.data,
            "dtype": self.dtype,
            "shape": list(self.shape),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )


@runtime_checkable
class DTypeLikeProtocol(Protocol):
    """Protocol for objects exposing a canonical data type `.name` string."""

    @property
    def name(self) -> str:
        """Return the canonical string name of the data type.

        Returns:
            Data type name string.
        """
        ...


@runtime_checkable
class ShapeDtypeProtocol(Protocol):
    """Protocol for array-like objects exposing `shape` and `dtype` attributes."""

    @property
    def shape(self) -> tuple[Union[int, str, SymNode], ...]:
        """Return the dimensions of the array as a tuple of integers or symbolic dimensions.

        Returns:
            Tuple of dimension sizes.
        """
        ...

    @property
    def dtype(
        self,
    ) -> Union[
        DType,
        IrDType,
        Tier0DTypeLikeProtocol,
        DTypeLikeProtocol,
        str,
        type[Union[int, float, complex, bool]],
        JaxArrayLikeSpec,
        None,
    ]:
        """Return the element data type of the array.

        Returns:
            Element data type descriptor.
        """
        ...


@runtime_checkable
class ArrayLikeProtocol(ShapeDtypeProtocol, Protocol):
    """Structural protocol for array-like objects exposing `.tolist()`, `.shape`, and `.dtype`."""

    def tolist(self) -> Union[JaxArrayLikeSpec, NestedScalarList]:
        """Return the array contents as a Python scalar or nested list.

        Returns:
            Nested list or scalar value.
        """
        ...


@runtime_checkable
class ToListArrayProtocol(ShapeDtypeProtocol, Protocol):
    """Structural protocol for array objects exposing `.to_list()`, `.shape`, and `.dtype`."""

    def to_list(self) -> Sequence[Union[int, float, complex, bool]]:
        """Return the flattened scalar elements of the array.

        Returns:
            Sequence of scalar values.
        """
        ...


@runtime_checkable
class VariableLeafProtocol(Protocol):
    """Structural protocol for stateful variable leaf containers (e.g., `Param`, `BatchStat`, `LoRAParam`)."""

    def __init__(self, value: PyTree = None) -> None:
        """Initialize a variable leaf container with `value`.

        Args:
            value: Initial value to store in the variable leaf.
        """
        ...

    @property
    def value(self) -> ArrayLike:
        """Return the underlying array or scalar value stored in the variable.

        Returns:
            Underlying parameter value.
        """
        ...

    def copy(self) -> VariableLeafProtocol:
        """Return an independent copy of the variable container.

        Returns:
            Copied variable container.
        """
        ...

    def replace(self) -> VariableLeafProtocol:
        """Return a new variable container with updated value or metadata.

        Returns:
            Updated variable container.
        """
        ...


@runtime_checkable
class MetadataVariableLeafProtocol(VariableLeafProtocol, Protocol):
    """Structural protocol for metadata-carrying variable leaves supporting `has_metadata` and `replace(value)`."""

    def has_metadata(self, key: str) -> bool:
        """Check whether `key` exists in the variable's metadata dictionary.

        Args:
            key: Metadata key to check.

        Returns:
            True if `key` is present in metadata.
        """
        ...

    def replace(self, value: PyTree = None) -> VariableLeafProtocol:
        """Return a new variable container preserving metadata with updated `value`.

        Args:
            value: Replacement value to wrap.

        Returns:
            Updated variable container preserving metadata.
        """
        ...


CustomMappingChild: TypeAlias = Union[
    "PyTree",
    JaxArrayLikeSpec,
    SerializedTensorLeaf,
    Iterable["CustomMappingChild"],
]


@runtime_checkable
class CustomMappingPyTreeProtocol(Protocol):
    """Structural protocol for custom mapping PyTree containers (`State`, `FrozenDict`)."""

    def __init__(self, mapping: Mapping[str, PyTree] | None = None) -> None:
        """Initialize the mapping container from a dictionary of child entries.

        Args:
            mapping: Optional mapping of string keys to child PyTrees.
        """
        ...

    def keys(self) -> Iterable[str]:
        """Return an iterable over the mapping keys.

        Returns:
            Iterable of string keys.
        """
        ...

    def __getitem__(self, key: str) -> CustomMappingChild:
        """Retrieve a child PyTree value by key.

        Args:
            key: String key to look up.

        Returns:
            Child PyTree value.
        """
        ...

    def __len__(self) -> int:
        """Return the number of entries in the mapping.

        Returns:
            Number of entries.
        """
        ...

    def __iter__(self) -> Iterator[str]:
        """Iterate over the keys in the mapping.

        Returns:
            Iterator over string keys.
        """
        ...


@runtime_checkable
class MappableDataclassProtocol(Protocol):
    """Structural protocol for `zero_chex` mappable dataclass PyTree nodes."""

    def chex_mappable_fields(self) -> tuple[str, ...]:
        """Return the ordered tuple of field names in the dataclass.

        Returns:
            Tuple of field names.
        """
        ...

    def chex_field_values(self) -> tuple[CustomMappingChild, ...]:
        """Return the ordered tuple of field values in the dataclass.

        Returns:
            Tuple of field values.
        """
        ...


@runtime_checkable
class FutureResultProtocol(Protocol):
    """Structural protocol for asynchronous checkpoint futures exposing `.result()`."""

    def result(self) -> Union[PyTree, StateDictTree]:
        """Wait for and return the resolved checkpoint PyTree payload.

        Returns:
            Resolved PyTree or serialized state dictionary tree.
        """
        ...


FilterTarget: TypeAlias = Union[
    VariableLeafProtocol,
    JaxArray,
    Tensor,
    SerializedTensorLeaf,
    MaskedNode,
    ArrayLikeProtocol,
    ToListArrayProtocol,
    ShapeDtypeProtocol,
    int,
    float,
    str,
    bool,
    None,
]
FilterCallable: TypeAlias = Callable[[tuple[str, ...], FilterTarget], bool]


@runtime_checkable
class FilterPredicateProtocol(Protocol):
    """Structural protocol matching composable `(path, value) -> bool` filter objects (e.g., NNX `Filter`)."""

    def __call__(self, path: tuple[str, ...], value: FilterTarget) -> bool:
        """Evaluate whether `(path, value)` satisfies this filter predicate.

        Args:
            path: Tuple of string key/attribute path segments from the root.
            value: Candidate variable container or leaf value.

        Returns:
            True if `(path, value)` matches the predicate.
        """
        ...

    def __invert__(self) -> FilterPredicateProtocol:
        """Return the logical negation of this filter predicate.

        Returns:
            Negated filter predicate.
        """
        ...


FilterSpec: TypeAlias = Union[
    FilterPredicateProtocol,
    type[VariableLeafProtocol],
]

_PRIMITIVE_NON_FILTER_TYPES: tuple[
    type[Union[bool, int, float, complex, str, bytes]], ...
] = (
    bool,
    int,
    float,
    complex,
    str,
    bytes,
)


def is_filter_spec_object(
    candidate: Union[
        MaskOrFn,
        PyTree,
        FilterSpec,
        Schedule,
        Callable[[Params], PyTree],
        type[Union[int, float, bool, str, Sequence[int]]],
        str,
    ],
) -> TypeGuard[FilterSpec]:
    """Check structurally whether `candidate` is a composable filter object or variable leaf class.

    Args:
        candidate: Object to inspect as a filter specification.

    Returns:
        True if `candidate` is a `FilterPredicateProtocol` instance or non-primitive variable class.
    """
    if not isinstance(candidate, type) and isinstance(
        candidate, FilterPredicateProtocol
    ):
        return True
    if isinstance(candidate, type) and candidate not in _PRIMITIVE_NON_FILTER_TYPES:
        return not issubclass(candidate, (tuple, list, dict, set, frozenset))
    return False


def is_mask_fn(
    candidate: Union[MaskOrFn, PyTree],
) -> TypeIs[Callable[[Params], MaskTree]]:
    """Check whether `candidate` is a 1-arg `(Params) -> MaskTree` callable rather than a `FilterSpec`.

    Args:
        candidate: Candidate mask specification.

    Returns:
        True if `candidate` is callable and not a `FilterPredicateProtocol` or variable class.
    """
    if is_filter_spec_object(candidate):
        return False
    return callable(candidate)


def to_filter_predicate(
    spec: Union[FilterSpec, FilterCallable, str, bool, None],
) -> FilterCallable:
    """Compile a structural filter specification into a total `(path, value) -> bool` callable.

    Args:
        spec: `FilterPredicateProtocol` instance, variable class, path substring, boolean, `None`,
            or `(path, value) -> bool` callable.

    Returns:
        Total predicate function `(path, value) -> bool`.
    """
    if not isinstance(spec, type) and isinstance(spec, FilterPredicateProtocol):

        def _eval_proto(path: tuple[str, ...], value: FilterTarget) -> bool:
            """Delegate evaluation to the `FilterPredicateProtocol` instance.

            Args:
                path: Tuple of string path segments.
                value: Candidate leaf or variable value.

            Returns:
                Boolean match outcome.
            """
            return bool(spec(path, value))

        return _eval_proto
    if spec is True:

        def _always_true(path: tuple[str, ...], value: FilterTarget) -> bool:
            """Match every `(path, value)` pair unconditionally.

            Args:
                path: Tuple of string path segments.
                value: Candidate leaf or variable value.

            Returns:
                Always `True`.
            """
            del path, value
            return True

        return _always_true
    if spec is False or spec is None:

        def _always_false(path: tuple[str, ...], value: FilterTarget) -> bool:
            """Reject every `(path, value)` pair unconditionally.

            Args:
                path: Tuple of string path segments.
                value: Candidate leaf or variable value.

            Returns:
                Always `False`.
            """
            del path, value
            return False

        return _always_false
    if isinstance(spec, str):
        needle = spec

        def _match_path(path: tuple[str, ...], value: FilterTarget) -> bool:
            """Check whether `needle` appears in `path`.

            Args:
                path: Tuple of string path segments.
                value: Candidate leaf or variable value.

            Returns:
                True if `needle` matches a path segment or joined path.
            """
            del value
            if "/" in needle:
                return needle in "/".join(path)
            if "." in needle:
                return needle in ".".join(path)
            return any(needle in seg for seg in path)

        return _match_path
    if isinstance(spec, type):
        target_cls = spec

        def _match_type(path: tuple[str, ...], value: FilterTarget) -> bool:
            """Check whether `value` is an instance of `target_cls`.

            Args:
                path: Tuple of string path segments.
                value: Candidate leaf or variable value.

            Returns:
                True if `isinstance(value, target_cls)`.
            """
            del path
            return isinstance(value, target_cls)

        return _match_type
    return spec


@runtime_checkable
class RngStreamProtocol(Protocol):
    """Structural protocol for stateful PRNG key streams (e.g., `RngStream`)."""

    def fork(self) -> ArrayLike:
        """Fork a new PRNG key from this stream.

        Returns:
            Forked PRNG key array.
        """
        ...

    def __call__(self) -> ArrayLike:
        """Draw the next deterministic PRNG key from this stream.

        Returns:
            Next PRNG key array.
        """
        ...


@runtime_checkable
class NamedRngsProtocol(Protocol):
    """Structural protocol for named collections of PRNG streams (e.g., `Rngs`)."""

    @property
    def params(self) -> RngStreamProtocol:
        """Return the `'params'` (or default fallback) PRNG stream.

        Returns:
            `RngStreamProtocol` stream instance.
        """
        ...

    def __call__(self, name: str = "default") -> ArrayLike:
        """Draw the next PRNG key from stream `name`.

        Args:
            name: Stream collection name (e.g. `'params'`, `'default'`).

        Returns:
            Next PRNG key array.
        """
        ...


@runtime_checkable
class BatchOperationProtocol(Protocol):
    """Structural protocol for dataset batching operations exposing `batch_size`."""

    @property
    def batch_size(self) -> int:
        """Return the configured positive integer batch size.

        Returns:
            Batch size integer.
        """
        ...


@runtime_checkable
class NumRecordsSamplerProtocol(Protocol):
    """Structural protocol for dataset index samplers exposing `num_records`."""

    @property
    def num_records(self) -> int:
        """Return the total number of records covered by the sampler.

        Returns:
            Total record count.
        """
        ...


@runtime_checkable
class DataLoaderProtocol(Protocol):
    """Structural protocol for dataset loaders exposing `operations`, `sampler`, and `data_source`."""

    @property
    def operations(
        self,
    ) -> Sequence[Union[BatchOperationProtocol, Sized, Callable[[PyTree], PyTree]]]:
        """Return the sequence of dataset transformation operations attached to the loader.

        Returns:
            Sequence of operations (including optional `BatchOperationProtocol` items).
        """
        ...

    @property
    def sampler(self) -> Sized:
        """Return the underlying sampler sizing the epoch.

        Returns:
            Sized sampler object.
        """
        ...

    @property
    def data_source(self) -> Union[Sized, None]:
        """Return the optional backing data source when the sampler length is zero.

        Returns:
            Optional sized data source.
        """
        ...


@runtime_checkable
class OptStateProtocol(Protocol):
    """Structural protocol for all `zero-optax` state containers (`NamedTuple` or `@dataclass`)."""

    @property
    def _fields(self) -> tuple[str, ...]:
        """Return the tuple of field names defined on the state class.

        Returns:
            Tuple of field names.
        """
        ...

    def _asdict(self) -> dict[str, PyTree]:
        """Return an ordered mapping from field names to their current state values.

        Returns:
            Dictionary mapping field names to state values.
        """
        ...

    @classmethod
    def _make(
        cls, iterable: Sequence[PyTree]
    ) -> Union[tuple[PyTree, ...], Mapping[str, PyTree]]:
        """Construct a new state instance from a sequence of field values matching `_fields`.

        Args:
            iterable: Sequence of field values matching `_fields`.

        Returns:
            Reconstructed state container instance.
        """
        ...


@runtime_checkable
class NamedTupleProtocol(OptStateProtocol, Protocol):
    """Structural protocol for identifying NamedTuple instances without reflection."""

    @classmethod
    def _make(cls, iterable: Sequence[PyTree]) -> tuple[PyTree, ...]:
        """Construct a new NamedTuple instance from a sequence of field values.

        Args:
            iterable: Sequence of field values matching `_fields`.

        Returns:
            Reconstructed NamedTuple instance (which is a tuple subclass).
        """
        ...

    def __len__(self) -> int:
        """Return the number of fields in the NamedTuple.

        Returns:
            Number of fields.
        """
        ...

    def __iter__(self) -> Iterator[PyTree]:
        """Iterate over the field values in the NamedTuple.

        Returns:
            Iterator over field values.
        """
        ...


Array: TypeAlias = Tensor
Scalar: TypeAlias = Union[int, float, bool]
ArrayLike: TypeAlias = Union[
    Tensor,
    JaxArray,
    Scalar,
    ArrayLikeProtocol,
    ToListArrayProtocol,
    ShapeDtypeProtocol,
    VariableLeafProtocol,
    Sequence["ArrayLike"],
]
DTypeLike: TypeAlias = Union[
    DType,
    IrDType,
    Tier0DTypeLikeProtocol,
    DTypeLikeProtocol,
    str,
    type[int],
    type[float],
    type[bool],
    None,
]

TensorLeaf: TypeAlias = Union[
    Tensor,
    JaxArray,
    float,
    int,
    bool,
    MaskedNode,
    SerializedTensorLeaf,
    ArrayLikeProtocol,
    ToListArrayProtocol,
    ShapeDtypeProtocol,
    VariableLeafProtocol,
    None,
]
PyTree: TypeAlias = Union[
    TensorLeaf,
    tuple["PyTree", ...],
    list["PyTree"],
    Mapping[str, "PyTree"],
    CustomMappingPyTreeProtocol,
    MappableDataclassProtocol,
]
Params: TypeAlias = PyTree
Updates: TypeAlias = PyTree

StateDictTree: TypeAlias = Union[
    int,
    float,
    bool,
    str,
    SerializedTensorLeaf,
    tuple["StateDictTree", ...],
    list["StateDictTree"],
    dict[str, "StateDictTree"],
    None,
]

MaskTree: TypeAlias = Union[
    bool,
    FilterPredicateProtocol,
    type[VariableLeafProtocol],
    VariableLeafProtocol,
    tuple["MaskTree", ...],
    list["MaskTree"],
    Mapping[str, "MaskTree"],
    CustomMappingPyTreeProtocol,
]
MaskOrFn: TypeAlias = Union[
    MaskTree,
    Callable[[Params], MaskTree],
    None,
]

Schedule: TypeAlias = Callable[[Union[int, Tensor]], Union[float, Tensor]]
ScalarOrSchedule: TypeAlias = Union[float, int, Tensor, Schedule]
ReduceFn: TypeAlias = Callable[[Tensor], Tensor]


__all__ = [
    "SCALAR_TANGENT_EQ",
    "SCALAR_TANGENT_MONOID",
    "TREE_DEF_EQ",
    "TREE_DEF_HASH",
    "TREE_DEF_PRETTY",
    "Array",
    "ArrayLike",
    "ArrayLikeProtocol",
    "AttrKeyEntry",
    "BatchOperationProtocol",
    "CustomMappingChild",
    "CustomMappingPyTreeProtocol",
    "DType",
    "DTypeLike",
    "DTypeLikeProtocol",
    "DataLoaderProtocol",
    "DictKeyEntry",
    "FilterCallable",
    "FilterPredicateProtocol",
    "FilterSpec",
    "FilterTarget",
    "FlattenedIndexKeyEntry",
    "FutureResultProtocol",
    "IrDType",
    "JaxArray",
    "MappableDataclassProtocol",
    "MaskOrFn",
    "MaskTree",
    "MaskedNode",
    "MetadataVariableLeafProtocol",
    "NamedRngsProtocol",
    "NamedTupleProtocol",
    "NestedScalarList",
    "NumRecordsSamplerProtocol",
    "OptStateProtocol",
    "Params",
    "PyTree",
    "PyTreeNodeTypeclass",
    "ReduceFn",
    "RngStreamProtocol",
    "Scalar",
    "ScalarOrSchedule",
    "ScalarTangentElem",
    "Schedule",
    "SequenceKeyEntry",
    "SerializedTensorLeaf",
    "ShapeDtypeProtocol",
    "SpatialLayout",
    "StateDictTree",
    "StateParadigm",
    "TangentKind",
    "Tensor",
    "TensorLeaf",
    "Tier0DType",
    "Tier0DTypeLikeProtocol",
    "ToListArrayProtocol",
    "TreeDef",
    "Updates",
    "VariableLeafProtocol",
    "is_filter_spec_object",
    "is_mask_fn",
    "parse_tier0_dtype_result",
    "to_filter_predicate",
]
