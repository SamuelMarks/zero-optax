"""Self-contained structural protocol test doubles decoupling `zero_optax` tests from downstream repos."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Sized
from dataclasses import dataclass

import zero_jax
from zero_jax.numpy import ndarray as JaxArray

from zero_optax._tree import asarray, stack
from zero_optax._types import (
    ArrayLike,
    CustomMappingChild,
    FilterPredicateProtocol,
    FilterTarget,
    PyTree,
    StateDictTree,
    VariableLeafProtocol,
)


def ensure_jax_array(val: ArrayLike) -> JaxArray:
    """Convert `val` into a `zero_jax.numpy.ndarray` (`JaxArray`).

    Args:
        val: Input array-like scalar, sequence, or tensor.

    Returns:
        `JaxArray` wrapping the underlying compiler tensor.
    """
    if isinstance(val, JaxArray):
        return val
    return JaxArray(asarray(val))


@dataclass(frozen=True, slots=True)
class MockDTypeDescriptor:
    """Structural `DTypeLikeProtocol` double exposing `.name`.

    Attributes:
        name: Canonical element data type name.
    """

    name: str


class MockVariable:
    """Structural `MetadataVariableLeafProtocol` double with value and metadata preservation."""

    _value: ArrayLike
    metadata: dict[str, str]

    def __init__(self, value: ArrayLike | None = None, **metadata: str) -> None:
        """Initialize `MockVariable` with `value` and optional string `metadata`.

        Args:
            value: Initial tensor, array, or scalar value.
            **metadata: Arbitrary string metadata key-value entries.
        """
        coerced: ArrayLike = (
            value
            if isinstance(value, (JaxArray, int, float, bool))
            else (asarray(0.0) if value is None else asarray(value))
        )
        self._value = coerced
        self.metadata = dict(metadata)

    @property
    def value(self) -> ArrayLike:
        """Return the underlying array or scalar stored in this variable.

        Returns:
            Stored `ArrayLike` value.
        """
        return self._value

    def has_metadata(self, key: str) -> bool:
        """Check whether `key` exists in `self.metadata`.

        Args:
            key: Metadata key name.

        Returns:
            True if `key` is present in `self.metadata`.
        """
        return key in self.metadata

    def copy(self) -> MockVariable:
        """Return an independent copy of this variable container.

        Returns:
            Copied `MockVariable` of the same concrete subclass.
        """
        cls_type = type(self)
        return cls_type(self._value, **self.metadata)

    def replace(self, value: ArrayLike | None = None) -> VariableLeafProtocol:
        """Return a new variable of the same subclass preserving `self.metadata`.

        Args:
            value: Replacement value (retains `self._value` when `None`).

        Returns:
            Updated variable instance of the same concrete subclass.
        """
        cls_type = type(self)
        next_val: ArrayLike = self._value if value is None else value
        return cls_type(next_val, **self.metadata)


class MockParam(MockVariable):
    """Trainable parameter variable double (`Param`)."""


class MockLoRAParam(MockParam):
    """Low-rank adaptation parameter variable double (`LoRAParam`)."""


class MockBatchStat(MockVariable):
    """Non-trainable batch statistic variable double (`BatchStat`)."""


class OptState(MockVariable):
    """Optimizer step variable double named `OptState` for class-name path lookup tests."""


class OptVariable(MockVariable):
    """Optimizer state wrapper variable double (`OptVariable`)."""


class MockStateMapping:
    """Structural `CustomMappingPyTreeProtocol` double representing an NNX `State` tree."""

    _data: dict[str, PyTree]

    def __init__(self, mapping: Mapping[str, PyTree] | None = None) -> None:
        """Initialize `MockStateMapping` from an optional mapping.

        Args:
            mapping: Optional dictionary of string keys to child PyTrees.
        """
        self._data = dict(mapping) if mapping is not None else {}

    def keys(self) -> Iterable[str]:
        """Return an iterable over mapping keys.

        Returns:
            Iterable of string keys.
        """
        return self._data.keys()

    def __getitem__(self, key: str) -> CustomMappingChild:
        """Retrieve a child PyTree entry by `key`.

        Args:
            key: String key to look up.

        Returns:
            Child PyTree entry.
        """
        return self._data[key]

    def __len__(self) -> int:
        """Return the number of entries in the state mapping.

        Returns:
            Entry count.
        """
        return len(self._data)

    def __iter__(self) -> Iterator[str]:
        """Iterate over string keys in the state mapping.

        Returns:
            Iterator over string keys.
        """
        return iter(self._data)


class MockFrozenDict(MockStateMapping):
    """Structural `CustomMappingPyTreeProtocol` double representing an immutable `FrozenDict`."""


class MockOfTypeFilter:
    """Composable `FilterPredicateProtocol` double matching instances of `target_type`."""

    target_type: type[MockVariable]
    negated: bool

    def __init__(
        self,
        target_type: type[MockVariable],
        *,
        negated: bool = False,
    ) -> None:
        """Initialize `MockOfTypeFilter` for `target_type`.

        Args:
            target_type: Target `MockVariable` subclass to match.
            negated: Whether to invert the `isinstance` check.
        """
        self.target_type = target_type
        self.negated = negated

    def __call__(self, path: tuple[str, ...], value: FilterTarget) -> bool:
        """Evaluate whether `value` matches `self.target_type`.

        Args:
            path: Tuple of string path segments.
            value: Candidate leaf or variable container.

        Returns:
            Boolean filter match result.
        """
        del path
        matched = isinstance(value, self.target_type)
        return not matched if self.negated else matched

    def __invert__(self) -> FilterPredicateProtocol:
        """Return the logical negation of this filter.

        Returns:
            Negated `MockOfTypeFilter`.
        """
        return MockOfTypeFilter(self.target_type, negated=not self.negated)


class MockRngStream:
    """Structural `RngStreamProtocol` double backed by `zero_jax.random`."""

    _seed: int
    _count: int

    def __init__(self, seed: int = 0) -> None:
        """Initialize `MockRngStream` with an integer `seed`.

        Args:
            seed: Initial integer PRNG seed.
        """
        self._seed = seed
        self._count = 0

    def __call__(self) -> JaxArray:
        """Draw the next folded `zero_jax.random.PRNGKey`.

        Returns:
            2-element `JaxArray` PRNG key.
        """
        base = zero_jax.random.PRNGKey(self._seed)
        folded = zero_jax.random.fold_in(base, self._count)
        self._count += 1
        assert isinstance(folded, JaxArray)
        return folded

    def fork(self) -> JaxArray:
        """Fork a new PRNG key from this stream.

        Returns:
            Forked 2-element `JaxArray` PRNG key.
        """
        return self()


class MockRngs:
    """Structural `NamedRngsProtocol` double managing named `MockRngStream` instances."""

    _default_stream: MockRngStream
    _params_stream: MockRngStream

    def __init__(self, seed: int = 0) -> None:
        """Initialize `MockRngs` with deterministic streams derived from `seed`.

        Args:
            seed: Base integer seed.
        """
        self._default_stream = MockRngStream(seed)
        self._params_stream = MockRngStream(seed + 17)

    @property
    def params(self) -> MockRngStream:
        """Return the `'params'` `MockRngStream`.

        Returns:
            Parameter `MockRngStream` instance.
        """
        return self._params_stream

    def __call__(self, name: str = "default") -> JaxArray:
        """Draw the next PRNG key from stream `name`.

        Args:
            name: Stream identifier (`'params'` or `'default'`).

        Returns:
            Next 2-element `JaxArray` PRNG key.
        """
        if name == "params":
            return self._params_stream()
        return self._default_stream()


@dataclass(frozen=True, slots=True)
class MockOrbaxFuture:
    """Structural `FutureResultProtocol` double wrapping a restored state dictionary payload.

    Attributes:
        payload: Restored `PyTree` or `StateDictTree` value returned by `.result()`.
    """

    payload: PyTree | StateDictTree

    def result(self) -> PyTree | StateDictTree:
        """Return the wrapped checkpoint payload.

        Returns:
            Restored `PyTree` or `StateDictTree`.
        """
        return self.payload


@dataclass(frozen=True, slots=True)
class MockBatchOperation:
    """Structural `BatchOperationProtocol` double exposing `batch_size`.

    Attributes:
        batch_size: Positive integer batch size.
    """

    batch_size: int


@dataclass(frozen=True, slots=True)
class MockSequentialSampler:
    """Structural `NumRecordsSamplerProtocol` and `Sized` double exposing `num_records`.

    Attributes:
        num_records: Total number of records in the dataset.
    """

    num_records: int

    def __len__(self) -> int:
        """Return `self.num_records`.

        Returns:
            Integer record count.
        """
        return self.num_records


class MockEmptySampler:
    """Zero-length `Sized` sampler double exercising `data_source` fallback sizing."""

    def __len__(self) -> int:
        """Return `0` so `DataLoaderProtocol` falls back to `len(data_source)`.

        Returns:
            Always `0`.
        """
        return 0


class MockDataLoader:
    """Structural `DataLoaderProtocol` double supporting batch iteration and `steps_per_epoch_from_grain`."""

    _records: list[dict[str, JaxArray]]
    _sampler: Sized
    _operations: Sequence[MockBatchOperation | Callable[[PyTree], PyTree]]

    def __init__(
        self,
        data_source: Sequence[dict[str, JaxArray]] | Sequence[int],
        sampler: Sized,
        operations: Sequence[MockBatchOperation | Callable[[PyTree], PyTree]],
    ) -> None:
        """Initialize `MockDataLoader`.

        Args:
            data_source: Backing sequence of dataset records or integer indices.
            sampler: `Sized` sampler object.
            operations: Sequence of transform/batch operations.
        """
        self._records = [item for item in data_source if isinstance(item, dict)]
        self._data_source_sized: Sized = data_source
        self._sampler = sampler
        self._operations = operations

    @property
    def operations(self) -> Sequence[MockBatchOperation | Callable[[PyTree], PyTree]]:
        """Return the configured loader operations.

        Returns:
            Sequence of operations.
        """
        return self._operations

    @property
    def sampler(self) -> Sized:
        """Return the loader's sampler.

        Returns:
            `Sized` sampler.
        """
        return self._sampler

    @property
    def data_source(self) -> Sized | None:
        """Return the backing `Sized` data source.

        Returns:
            Backing `Sized` data source.
        """
        return self._data_source_sized

    def iter_batches(self) -> Iterator[dict[str, JaxArray]]:
        """Yield stacked `JaxArray` batches according to `MockBatchOperation`.

        Yields:
            Dictionary mapping `'x'` and `'y'` to stacked `JaxArray` batches.
        """
        bsize = 1
        for op in self._operations:
            if isinstance(op, MockBatchOperation):
                bsize = op.batch_size
                break
        for start in range(0, len(self._records), bsize):
            chunk = self._records[start : start + bsize]
            if not chunk:
                continue
            x_stack = JaxArray(stack([rec["x"] for rec in chunk], axis=0))
            y_stack = JaxArray(stack([rec["y"] for rec in chunk], axis=0))
            assert isinstance(x_stack, JaxArray)
            assert isinstance(y_stack, JaxArray)
            yield {"x": x_stack, "y": y_stack}
