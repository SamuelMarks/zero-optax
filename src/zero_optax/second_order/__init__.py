"""Second-order curvature utilities (`hvp`, `hessian_diag`, `fisher_diag`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Union

import zero_jax
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.ops import matmul as _compiler_matmul

from zero_optax._algebra.errors import ShapeRankDomainFault, raise_optax_domain_error
from zero_optax._tree import (
    abs_tensor,
    arange,
    asarray,
    concrete_shape,
    power,
    reduce_max,
    reduce_sum,
    sqrt,
    tree_l2_norm,
    tree_scale,
    tree_sub,
    tree_vdot,
    where,
)
from zero_optax._types import (
    ArrayLike,
    Params,
    PyTree,
    Scalar,
    Tensor,
)
from zero_optax.tree_utils._random import RngKeyLike, _extract_seed_int
from zero_optax.wrappers import _flatten_pytree_to_1d, _unflatten_1d_to_pytree

LossFn = Callable[[Params, ArrayLike, ArrayLike], Union[Scalar, Tensor]]


def _flat_grad_1d(
    loss: LossFn,
    flat_p: Tensor,
    params_template: Params,
    meta: list[tuple[tuple[int, ...], str] | None],
    inputs: ArrayLike,
    targets: ArrayLike,
    eps: float = 1e-4,
) -> Tensor:
    """Compute central-difference gradient of `loss` with respect to 1D `flat_p`.

    Args:
        loss: Scalar loss function `loss(params, inputs, targets)`.
        flat_p: 1D flattened parameter `Tensor`.
        params_template: Template PyTree structure for `params`.
        meta: Leaf shape and dtype metadata from `_flatten_pytree_to_1d`.
        inputs: Input batch passed to `loss`.
        targets: Target batch passed to `loss`.
        eps: Finite-difference step size.

    Returns:
        1D gradient `Tensor` of the same shape as `flat_p`.
    """
    n = concrete_shape(flat_p)[0]
    idx_vec = arange(n)
    g_out: list[float] = []
    for idx in range(n):
        basis = where(idx_vec == idx, eps, 0.0)
        p_plus = _unflatten_1d_to_pytree(flat_p + basis, params_template, meta)
        p_minus = _unflatten_1d_to_pytree(flat_p - basis, params_template, meta)
        fp = float(asarray(loss(p_plus, inputs, targets)).item())
        fm = float(asarray(loss(p_minus, inputs, targets)).item())
        g_out.append((fp - fm) / (2.0 * eps))
    return asarray(g_out)


def hvp(
    loss: LossFn,
    v: ArrayLike,
    params: Params,
    inputs: ArrayLike,
    targets: ArrayLike,
) -> Tensor:
    """Perform a Hessian-vector product `H(loss)(params) @ v` flattened to 1D.

    Args:
        loss: Scalar loss function `loss(params, inputs, targets)`.
        v: 1D vector of length equal to the total number of parameters in `params`.
        params: Model parameters PyTree.
        inputs: Input batch passed to `loss`.
        targets: Target batch passed to `loss`.

    Returns:
        1D `Tensor` representing `H(params) @ v`.

    Raises:
        ValueError: If `v` is not a 1D vector matching the flattened size of `params`.
    """
    flat_p_t, meta = _flatten_pytree_to_1d(params)
    v_t = asarray(v)
    v_shape = concrete_shape(v_t)
    n = concrete_shape(flat_p_t)[0]
    if v_t.ndim != 1 or v_shape[0] != n:
        raise_optax_domain_error(
            ShapeRankDomainFault(
                actual_shape=v_shape,
                expected_pattern=f"({n},)",
                operation=f"`v` must be a 1D vector of size {n}, got shape {v_shape}.",
            )
        )

    eps_h = 1e-3
    g_plus = _flat_grad_1d(loss, flat_p_t + eps_h * v_t, params, meta, inputs, targets)
    g_minus = _flat_grad_1d(loss, flat_p_t - eps_h * v_t, params, meta, inputs, targets)
    return (g_plus - g_minus) / (2.0 * eps_h)


def hessian_diag(
    loss: LossFn,
    params: Params,
    inputs: ArrayLike,
    targets: ArrayLike,
) -> Tensor:
    """Compute the diagonal of the Hessian of `loss` at `(params, inputs, targets)`.

    Args:
        loss: Scalar loss function `loss(params, inputs, targets)`.
        params: Model parameters PyTree.
        inputs: Input batch passed to `loss`.
        targets: Target batch passed to `loss`.

    Returns:
        1D `Tensor` containing the diagonal entries of the Hessian matrix.
    """
    flat_p_t, meta = _flatten_pytree_to_1d(params)
    n = concrete_shape(flat_p_t)[0]
    f0 = float(asarray(loss(params, inputs, targets)).item())
    eps = 1e-3
    idx_vec = arange(n)
    diag: list[float] = []
    for idx in range(n):
        basis = where(idx_vec == idx, eps, 0.0)
        p_plus = _unflatten_1d_to_pytree(flat_p_t + basis, params, meta)
        p_minus = _unflatten_1d_to_pytree(flat_p_t - basis, params, meta)
        fp = float(asarray(loss(p_plus, inputs, targets)).item())
        fm = float(asarray(loss(p_minus, inputs, targets)).item())
        diag.append((fp - 2.0 * f0 + fm) / (eps * eps))
    return asarray(diag)


def fisher_diag(
    negative_log_likelihood: LossFn,
    params: Params,
    inputs: ArrayLike,
    targets: ArrayLike,
) -> Tensor:
    """Compute the diagonal of the observed Fisher information matrix `(grad(nll) ** 2)`.

    Args:
        negative_log_likelihood: Negative log-likelihood loss callable `fn(params, inputs, targets)`.
        params: Model parameters PyTree.
        inputs: Input batch passed to `negative_log_likelihood`.
        targets: Target batch passed to `negative_log_likelihood`.

    Returns:
        1D `Tensor` containing the squared gradient entries.
    """
    flat_p_t, meta = _flatten_pytree_to_1d(params)
    g_t = _flat_grad_1d(
        negative_log_likelihood, flat_p_t, params, meta, inputs, targets
    )
    return g_t * g_t


def _normalize_pytree_l2(tree: PyTree) -> PyTree:
    """Normalize a PyTree vector to unit L2 norm (leaving zero-norm trees unchanged).

    Args:
        tree: Input PyTree representing a vector.

    Returns:
        Unit-L2-normalized PyTree.
    """
    norm_val = float(tree_l2_norm(tree).item())
    if norm_val <= 0.0:
        return tree
    return tree_scale(1.0 / norm_val, tree)


def _mat_power(mat_m: Tensor, exp_p: int) -> Tensor:
    """Compute positive integer matrix power `mat_m ** exp_p` via binary exponentiation.

    Args:
        mat_m: Square 2D `Tensor` of shape `(n, n)`.
        exp_p: Positive integer exponent (`>= 1`).

    Returns:
        Square 2D `Tensor` equal to `mat_m` multiplied by itself `exp_p` times.
    """
    n = concrete_shape(mat_m)[0]
    acc = asarray(
        [[1.0 if r == c else 0.0 for c in range(n)] for r in range(n)],
        dtype=mat_m.dtype,
    )
    base = mat_m
    rem = max(int(exp_p), 1)
    while rem > 0:
        if (rem % 2) == 1:
            acc = ensure_tensor(_compiler_matmul(acc, base))
        rem //= 2
        if rem > 0:
            base = ensure_tensor(_compiler_matmul(base, base))
    return acc


def power_iteration(
    matrix: ArrayLike | Callable[[PyTree], PyTree],
    *,
    v0: PyTree | None = None,
    num_iters: int = 100,
    error_tolerance: float = 1e-6,
    precision: str | int | None = None,
    key: RngKeyLike | None = None,
) -> tuple[Tensor, PyTree]:
    """Compute the dominant eigenvalue and unit eigenvector via power iteration.

    Args:
        matrix: Square matrix `ArrayLike` or matrix-vector product callable `(PyTree) -> PyTree`.
        v0: Optional initial vector or PyTree estimate of the dominant eigenvector.
        num_iters: Maximum number of power iterations.
        error_tolerance: Relative residual norm threshold for early convergence termination.
        precision: Optional XLA matmul precision hint (accepted for signature parity).
        key: Optional PRNG key or integer seed used to initialize `v0` when `v0` is `None`.

    Returns:
        Tuple `(dominant_eigenvalue, normalized_eigenvector)`.

    Raises:
        ValueError: If `matrix` is a callable and `v0` is `None`.
    """
    del precision
    if callable(matrix):
        if v0 is None:
            raise ValueError("v0 must be provided when `matrix` is a callable.")
        mvp: Callable[[PyTree], PyTree] = matrix
        init_v: PyTree = v0
    else:
        mat_t = asarray(matrix)

        def _array_mvp(vec: PyTree) -> PyTree:
            """Compute matrix-vector product `mat_t @ vec`.

            Args:
                vec: Input vector PyTree leaf.

            Returns:
                Product `Tensor`.
            """
            return ensure_tensor(
                _compiler_matmul(mat_t, asarray(vec, dtype=mat_t.dtype))
            )

        mvp = _array_mvp
        if v0 is None:
            seed_int = _extract_seed_int(0 if key is None else key)
            vec_dim = concrete_shape(mat_t)[-1]
            u_arr = zero_jax.random.uniform(
                zero_jax.random.PRNGKey(seed_int),
                shape=(vec_dim,),
                minval=-1.0,
                maxval=1.0,
            )
            init_v = asarray(u_arr, dtype=mat_t.dtype)
        else:
            init_v = v0

    eigvec = _normalize_pytree_l2(init_v)
    z = mvp(eigvec)
    eig = asarray(0.0)
    tol = float(error_tolerance)
    max_iters = max(int(num_iters), 0)

    for step_idx in range(max_iters):
        if step_idx > 0:
            eig_f = float(eig.item())
            residual = tree_sub(z, tree_scale(eig_f, eigvec))
            rel_err = (
                float(tree_l2_norm(residual).item()) / abs(eig_f)
                if abs(eig_f) > 0.0
                else float("inf")
            )
            if rel_err <= tol:
                break
        eigvec = _normalize_pytree_l2(z)
        z = mvp(eigvec)
        eig = tree_vdot(eigvec, z)

    normalized_eigenvector = _normalize_pytree_l2(z)
    return eig, normalized_eigenvector


def matrix_inverse_pth_root(
    matrix: ArrayLike,
    p: int,
    num_iters: int = 100,
    ridge_epsilon: float = 1e-6,
    error_tolerance: float = 1e-6,
    precision: str | int | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute `matrix ** (-1 / p)` for a symmetric PSD matrix via coupled Newton iterations.

    Args:
        matrix: Symmetric positive semi-definite square matrix `ArrayLike`.
        p: Positive integer root exponent.
        num_iters: Maximum number of coupled Newton iterations.
        ridge_epsilon: Relative ridge damping added to make `matrix` strictly positive definite.
        error_tolerance: Maximum infinity-norm residual `||M - I||_max` for early stopping.
        precision: Optional XLA matmul precision hint (accepted for signature parity).

    Returns:
        Tuple `(inverse_pth_root_matrix, terminal_error)`.
    """
    mat_orig = asarray(matrix)
    mat_t = asarray(mat_orig, dtype="float32")
    matrix_size = concrete_shape(mat_t)[0]
    p_int = max(int(p), 1)
    alpha = -1.0 / float(p_int)
    max_ev, _ = power_iteration(
        mat_t,
        num_iters=100,
        error_tolerance=1e-6,
        precision=precision,
    )
    eff_ridge = float(ridge_epsilon) * max(float(max_ev.item()), 1e-16)

    if matrix_size == 1:
        res_1x1 = asarray(power(mat_t + eff_ridge, alpha), dtype=mat_orig.dtype)
        return res_1x1, asarray(0.0)

    identity = asarray(
        [
            [1.0 if r == c else 0.0 for c in range(matrix_size)]
            for r in range(matrix_size)
        ],
        dtype="float32",
    )
    damped_matrix = mat_t + eff_ridge * identity
    frob_norm = float(sqrt(reduce_sum(damped_matrix * damped_matrix)).item())
    z_val = (1.0 + float(p_int)) / (2.0 * max(frob_norm, 1e-16))
    mat_m = damped_matrix * z_val
    error_val = float(reduce_max(abs_tensor(mat_m - identity)).item())
    mat_h = identity * (z_val ** (1.0 / float(p_int)))
    old_mat_h = mat_h
    run_step = True
    tol = float(error_tolerance)
    max_steps = max(int(num_iters), 0)
    step = 0

    while step < max_steps and error_val > tol and run_step:
        mat_m_i = (1.0 - alpha) * identity + alpha * mat_m
        new_mat_m = ensure_tensor(_compiler_matmul(_mat_power(mat_m_i, p_int), mat_m))
        new_mat_h = ensure_tensor(_compiler_matmul(mat_h, mat_m_i))
        new_error = float(reduce_max(abs_tensor(new_mat_m - identity)).item())
        run_step = new_error < (error_val * 1.2)
        old_mat_h = mat_h
        mat_m = new_mat_m
        mat_h = new_mat_h
        error_val = new_error
        step += 1

    final_error = reduce_max(abs_tensor(mat_m - identity))
    chosen_h = mat_h if run_step else old_mat_h
    return asarray(chosen_h, dtype=mat_orig.dtype), final_error


__all__ = [
    "LossFn",
    "fisher_diag",
    "hessian_diag",
    "hvp",
    "matrix_inverse_pth_root",
    "power_iteration",
]
