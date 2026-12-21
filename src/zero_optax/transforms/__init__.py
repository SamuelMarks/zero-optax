"""zero_optax transforms package providing masking and combining transformations."""

from __future__ import annotations

from zero_optax.transforms import _combining, _masking
from zero_optax.transforms._combining import (
    LabelTree,
    MultiTransformState,
    PartitionState,
    chain,
    multi_transform,
    named_chain,
    partition,
)
from zero_optax.transforms._masking import (
    MaskedNode,
    MaskedState,
    apply_mask_tree,
    evaluate_filter_mask_tree,
    freeze,
    masked,
    resolve_mask,
)
from zero_optax.wrappers import (
    ConditionallyMaskState,
    ConditionallyTransformState,
    MaybeUpdateState,
    conditionally_mask,
    conditionally_transform,
    maybe_update,
)

__all__ = [
    "ConditionallyMaskState",
    "ConditionallyTransformState",
    "LabelTree",
    "MaskedNode",
    "MaskedState",
    "MaybeUpdateState",
    "MultiTransformState",
    "PartitionState",
    "_combining",
    "_masking",
    "apply_mask_tree",
    "chain",
    "conditionally_mask",
    "conditionally_transform",
    "evaluate_filter_mask_tree",
    "freeze",
    "masked",
    "maybe_update",
    "multi_transform",
    "named_chain",
    "partition",
    "resolve_mask",
]
