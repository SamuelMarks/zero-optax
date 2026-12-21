"""Adagrad optimizer."""

from __future__ import annotations

from typing import NamedTuple

from zero_optax._algebra.errors import (
    OptStateTypeDomainFault,
    raise_optax_domain_error,
)
from zero_optax._tree import asarray
from zero_optax._types import MaskOrFn, Params, ScalarOrSchedule, Updates
from zero_optax.base import (
    GradientTransformation,
    GradientTransformationExtraArgs,
    OptState,
    ScaleByScheduleState,
)
from zero_optax.combine import chain
from zero_optax.transform import (
    ScaleByRssState,
    add_decayed_weights,
    scale_by_adadelta,
    scale_by_adan,
    scale_by_learning_rate,
    scale_by_rss,
    trace,
)


class AdagradState(NamedTuple):
    """State for the Adagrad optimizer.

    Attributes:
        rss_state: State tracking the sum of squared gradients.
        scale_state: State tracking the schedule step count.
    """

    rss_state: ScaleByRssState
    scale_state: ScaleByScheduleState


def adagrad(
    learning_rate: ScalarOrSchedule,
    initial_accumulator_value: float = 0.1,
    eps: float = 1e-7,
) -> GradientTransformation[AdagradState]:
    """Create the Adagrad optimizer.

    Args:
        learning_rate: Global scaling factor or schedule callable.
        initial_accumulator_value: Starting value for the sum-of-squares accumulator.
        eps: Small constant added inside the square root for numerical stability.

    Returns:
        A `GradientTransformation` implementing Adagrad.
    """
    rss_tx = scale_by_rss(initial_accumulator_value=initial_accumulator_value, eps=eps)
    lr_tx = scale_by_learning_rate(learning_rate)

    def init_fn(params: Params) -> AdagradState:
        """Initialize the Adagrad state for `params`.

        Args:
            params: Model parameters PyTree.

        Returns:
            Initialized `AdagradState`.
        """
        return AdagradState(
            rss_state=rss_tx.init(params),
            scale_state=ScaleByScheduleState(count=asarray(0)),
        )

    def update_fn(
        updates: Updates,
        state: OptState,
        params: Params | None = None,
    ) -> tuple[Updates, AdagradState]:
        """Update sum-of-squares accumulator and compute Adagrad parameter updates.

        Args:
            updates: Gradient updates PyTree.
            state: Current `AdagradState`.
            params: Optional model parameters PyTree.

        Returns:
            Tuple of `(transformed_updates, new_adagrad_state)`.

        Raises:
            TypeError: If `state` is not an `AdagradState`.
        """
        if not isinstance(state, AdagradState):
            raise_optax_domain_error(
                OptStateTypeDomainFault(
                    expected_state="AdagradState",
                    actual_type=repr(type(state)),
                    transform_name="adagrad",
                )
            )
        rss_updates, next_rss = rss_tx.update(updates, state.rss_state, params)
        new_updates, _ = lr_tx.update(rss_updates, state.scale_state, params)
        return new_updates, AdagradState(
            rss_state=next_rss,
            scale_state=ScaleByScheduleState(count=state.scale_state.count + 1),
        )

    return GradientTransformation(init_fn, update_fn)


def nadagrad(
    learning_rate: ScalarOrSchedule,
    initial_accumulator_value: float = 0.1,
    eps: float = 1e-7,
    momentum: float = 0.9,
) -> GradientTransformation[tuple[OptState, ...]]:
    """Create the Nesterov-accelerated Adagrad (`nadagrad`) optimizer.

    Args:
        learning_rate: Global scaling factor or schedule callable.
        initial_accumulator_value: Starting value for the sum-of-squares accumulator.
        eps: Small constant added inside the square root for numerical stability.
        momentum: Exponential decay rate for Nesterov momentum accumulation.

    Returns:
        A `GradientTransformation` implementing Nesterov-accelerated Adagrad.
    """
    return chain(
        scale_by_rss(initial_accumulator_value=initial_accumulator_value, eps=eps),
        trace(decay=momentum, nesterov=True),
        scale_by_learning_rate(learning_rate),
    )


def adadelta(
    learning_rate: ScalarOrSchedule | None = None,
    rho: float = 0.9,
    eps: float = 1e-6,
    weight_decay: ScalarOrSchedule = 0.0,
    weight_decay_mask: MaskOrFn = None,
) -> GradientTransformationExtraArgs[tuple[OptState, ...]]:
    """Create the Adadelta optimizer.

    Args:
        learning_rate: Optional global scaling factor or schedule callable.
        rho: Decay rate for running averages of squared gradients and updates.
        eps: Small positive constant added to denominator square roots for stability.
        weight_decay: Weight decay coefficient or schedule.
        weight_decay_mask: Optional boolean mask PyTree or mask callable for weight decay.

    Returns:
        A `GradientTransformationExtraArgs` implementing Adadelta.
    """
    tx = chain(
        add_decayed_weights(weight_decay, mask=weight_decay_mask),
        scale_by_adadelta(rho=rho, eps=eps),
        scale_by_learning_rate(learning_rate),
    )
    return GradientTransformationExtraArgs(tx.init, tx.update)


def adan(
    learning_rate: ScalarOrSchedule,
    b1: float = 0.98,
    b2: float = 0.92,
    b3: float = 0.99,
    eps: float = 1e-8,
    eps_root: float = 1e-8,
    weight_decay: ScalarOrSchedule = 0.0,
    mask: MaskOrFn = None,
) -> GradientTransformationExtraArgs[tuple[OptState, ...]]:
    """Create the Adan (Adaptive Nesterov Momentum) optimizer.

    Args:
        learning_rate: Global scaling factor or schedule callable.
        b1: Exponential decay rate for first-order gradient moments.
        b2: Exponential decay rate for gradient-difference moments.
        b3: Exponential decay rate for Nesterov second-order squared moments.
        eps: Numerical stability constant added outside the denominator square root.
        eps_root: Numerical stability constant added inside the denominator square root.
        weight_decay: Weight decay regularization strength or schedule.
        mask: Optional boolean mask PyTree or mask callable for weight decay.

    Returns:
        A `GradientTransformationExtraArgs` implementing Adan.
    """
    tx = chain(
        scale_by_adan(b1=b1, b2=b2, b3=b3, eps=eps, eps_root=eps_root),
        add_decayed_weights(weight_decay, mask=mask),
        scale_by_learning_rate(learning_rate),
    )
    return GradientTransformationExtraArgs(tx.init, tx.update)


__all__ = [
    "AdagradState",
    "adadelta",
    "adagrad",
    "adan",
    "nadagrad",
]
