"""Adam optimizer."""

from __future__ import annotations

from typing import NamedTuple

from zero_optax._algebra.errors import (
    OptStateTypeDomainFault,
    raise_optax_domain_error,
)
from zero_optax._tree import asarray
from zero_optax._types import (
    DTypeLike,
    Params,
    ScalarOrSchedule,
    Updates,
)
from zero_optax.base import (
    GradientTransformation,
    OptState,
    ScaleByScheduleState,
)
from zero_optax.transform import (
    ScaleByAdamState,
    scale_by_adam,
    scale_by_learning_rate,
)


class AdamState(NamedTuple):
    """State for the Adam optimizer.

    Attributes:
        adam_state: State tracking step count and first/second moments.
        scale_state: State tracking the schedule step count.
    """

    adam_state: ScaleByAdamState
    scale_state: ScaleByScheduleState


def adam(
    learning_rate: ScalarOrSchedule,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    eps_root: float = 0.0,
    mu_dtype: DTypeLike = None,
    *,
    nesterov: bool = False,
) -> GradientTransformation[AdamState]:
    """Create the Adam optimizer.

    Args:
        learning_rate: Global scaling factor or schedule callable.
        b1: Exponential decay rate for the first moment estimate.
        b2: Exponential decay rate for the second moment estimate.
        eps: Small constant added outside the square root in the denominator.
        eps_root: Small constant added inside the square root in the denominator.
        mu_dtype: Optional data type for storing the first moment accumulator.
        nesterov: Whether to use Nesterov momentum for the first moment.

    Returns:
        A `GradientTransformation` implementing Adam.
    """
    adam_tx = scale_by_adam(
        b1=b1,
        b2=b2,
        eps=eps,
        eps_root=eps_root,
        mu_dtype=mu_dtype,
        nesterov=nesterov,
    )
    lr_tx = scale_by_learning_rate(learning_rate)

    def init_fn(params: Params) -> AdamState:
        """Initialize the Adam state for `params`.

        Args:
            params: Model parameters PyTree.

        Returns:
            Initialized `AdamState`.
        """
        return AdamState(
            adam_state=adam_tx.init(params),
            scale_state=ScaleByScheduleState(count=asarray(0)),
        )

    def update_fn(
        updates: Updates,
        state: OptState,
        params: Params | None = None,
    ) -> tuple[Updates, AdamState]:
        """Update Adam moments and compute bias-corrected parameter updates.

        Args:
            updates: Gradient updates PyTree.
            state: Current `AdamState`.
            params: Optional model parameters PyTree.

        Returns:
            Tuple of `(transformed_updates, new_adam_state)`.

        Raises:
            TypeError: If `state` is not an `AdamState`.
        """
        if not isinstance(state, AdamState):
            raise_optax_domain_error(
                OptStateTypeDomainFault(
                    expected_state="AdamState",
                    actual_type=repr(type(state)),
                    transform_name="adam",
                )
            )
        adam_updates, next_adam = adam_tx.update(updates, state.adam_state, params)
        new_updates, _ = lr_tx.update(adam_updates, state.scale_state, params)
        return new_updates, AdamState(
            adam_state=next_adam,
            scale_state=ScaleByScheduleState(count=state.scale_state.count + 1),
        )

    return GradientTransformation(init_fn, update_fn)


def nadam(
    learning_rate: ScalarOrSchedule,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    eps_root: float = 0.0,
    mu_dtype: DTypeLike = None,
) -> GradientTransformation[AdamState]:
    """Create the NAdam optimizer (Adam with Nesterov momentum).

    Args:
        learning_rate: Global scaling factor or schedule callable.
        b1: Exponential decay rate for the first moment estimate.
        b2: Exponential decay rate for the second moment estimate.
        eps: Small constant added outside the square root in the denominator.
        eps_root: Small constant added inside the square root in the denominator.
        mu_dtype: Optional data type for storing the first moment accumulator.

    Returns:
        A `GradientTransformation` implementing NAdam.
    """
    return adam(
        learning_rate=learning_rate,
        b1=b1,
        b2=b2,
        eps=eps,
        eps_root=eps_root,
        mu_dtype=mu_dtype,
        nesterov=True,
    )


__all__ = [
    "AdamState",
    "adam",
    "nadam",
]
