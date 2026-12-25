# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One-site local algebra shared by the ALS and AMEn sweeps.

The local right-hand side and operator (explicit or matrix-free) of a
single-core projected system, the solves that assemble and dispatch them for
linear systems and for eigenproblems, and the QR centre-shift helpers that
store a solved core orthogonal while moving the orthogonality centre to the
neighbour.
"""

import warnings
from typing import Optional, Tuple, Union

import numpy as np
import scipy.linalg as lin
import scipy.sparse.linalg as spla
from scipy.optimize import linear_sum_assignment

from ttnumpy import tensor_train
from ttnumpy.utils import _multiply_left, _multiply_right
from ttnumpy.solvers.common import (
    _SolverSettings,
    _solve_local_system,
    _SweepStats,
)

# Residual tolerance of the iterative local eigensolves, relative to the
# largest modulus of the wanted eigenvalues.
_LOCAL_EIGEN_RTOL = 1e-6

# Multiple of the rounding unit times the norm of the local operator below
# which the residual of an eigenpair is not resolved.
_ROUNDING_FACTOR = 10.0

_LOBPCG_MAX_ITERATIONS = 60

# Tolerance of the iterative local solves with a general operator, relative to
# the modulus of each eigenvalue. Tighter than for a Hermitian one, since the
# error of an eigenvalue is of first order in the residual, not of second.
_GENERAL_EIGEN_RTOL = 1e-10

_ARPACK_MAX_RESTARTS = 100

# Krylov vectors of an ARPACK run. With SciPy's default of 20 it can skip a
# conjugate pair whose real part is close to that of another one.
_ARPACK_BASIS_SIZE = 60

# Residual, relative to the Frobenius norm of a general local operator, up to
# which the span of the incoming states counts as invariant.
_INVARIANT_RTOL = 1e-6

# Smallest denominator of the mode-block preconditioner, relative to the
# largest modulus of the eigenvalues of the blocks.
_DENOMINATOR_FLOOR = 1e-3


def local_rhs_one_site(
    ind: int,
    left_env_b: list,
    right_env_b: list,
    b: tensor_train.TensorTrain,
) -> np.ndarray:
    """Right-hand side of the one-site local system at step ``ind``.

    Returns the flattened vector indexed (row_bond, row_mode_k, right_bond),
    matching the row space of the local operator. Both environments are taken
    at ``ind``; ``right_env_b[ind]`` covers sites ``ind + 1`` onwards.
    """
    b_loc = np.einsum(
        "ai,ajc,cl->ijl",
        left_env_b[ind],
        b.cores[ind][:, :, 0, :],
        right_env_b[ind],
        optimize="optimal",
    )
    return b_loc.reshape(-1)


def local_explicit_matrix_one_site(
    ind: int,
    left_env_A: list,
    right_env_A: list,
    A: tensor_train.TensorTrain,
) -> np.ndarray:
    """One-site local operator at step ``ind`` as an explicit matrix.

    Forms the full (rows x cols) matrix by contracting the left environment,
    the operator core and the right environment. Rows are ordered
    (row_bond, row_mode_k, right_bond) and columns (col_bond, col_mode_k,
    right_bond). Both environments are taken at ``ind``. Contrast
    :func:`local_operator_one_site`, which never forms this matrix.
    """
    A_loc = np.einsum(
        "iaj,aklb,mbn->ijklmn",
        left_env_A[ind],
        A.cores[ind],
        right_env_A[ind],
        optimize="optimal",
    )
    r_left = left_env_A[ind].shape[0]
    r_right = right_env_A[ind].shape[0]
    rows = r_left * A.row_modes[ind] * r_right
    cols = r_left * A.col_modes[ind] * r_right
    # reorder legs so all row indices precede all column indices
    return A_loc.transpose([1, 2, 5, 0, 3, 4]).reshape(rows, cols)


def local_operator_one_site(
    left_env: np.ndarray,
    A_k: np.ndarray,
    right_env: np.ndarray,
    size: int,
) -> spla.LinearOperator:
    """Matrix-free one-site local operator B = Psi . A_k . Phi.

    One-site analogue of ``local_operator_two_site``, applying B as a chain of
    small contractions instead of a matvec against the explicit matrix.

    Returns:
        LinearOperator of shape (size, size) with matvec and matmat.
    """
    r_left = left_env.shape[0]
    r_right = right_env.shape[0]
    in_shape = (r_left, A_k.shape[2], r_right)

    # Pairwise tensordot calls rather than one einsum: as in the two-site
    # operator, einsum's path optimizer degrades badly here.
    def matmat(block: np.ndarray) -> np.ndarray:
        # y indexed (i, l, m, z) with z the batch axis
        y = np.asarray(block).reshape(in_shape + (-1,))
        # contract the right environment over m: (i, l, z, b, n)
        t = np.tensordot(y, right_env, axes=(2, 0))
        # contract the operator core over (l, b): (i, z, n, a, k)
        t = np.tensordot(t, A_k, axes=((1, 3), (2, 3)))
        # contract the left environment over (i, a): (z, n, k, j)
        t = np.tensordot(t, left_env, axes=((0, 3), (0, 1)))
        # reorder to rows (j, k, n) with the batch axis last
        return t.transpose(3, 2, 1, 0).reshape(size, -1)

    return spla.LinearOperator(
        (size, size),
        matvec=lambda vec: matmat(vec).ravel(),
        matmat=matmat,
        dtype=np.result_type(left_env, A_k, right_env),
    )


def _solve_local_one_site(
    k: int,
    x: tensor_train.TensorTrain,
    A: tensor_train.TensorTrain,
    b: tensor_train.TensorTrain,
    left_env_A: list,
    right_env_A: list,
    left_env_b: list,
    right_env_b: list,
    settings: _SolverSettings,
    preserve_operator: bool = False,
    stats: Optional[_SweepStats] = None,
) -> Tuple[np.ndarray, Union[np.ndarray, spla.LinearOperator], np.ndarray]:
    """Assemble and solve the one-site local system at site ``k``.

    Chooses between the direct solve on the explicit matrix and the iterative
    solve based on the local system size, then returns the solution (a flat
    vector indexed (left_bond, mode_k, right_bond)) together with the
    operator that produced it and the local right-hand side. The operator and
    ``b_loc`` let AMEn measure the residual for residual-based truncation;
    pass ``preserve_operator`` there so a direct solve does not overwrite it.
    """
    size = x.bonds[k] * x.row_modes[k] * x.bonds[k + 1]
    b_loc = local_rhs_one_site(k, left_env_b, right_env_b, b)

    use_iterative = settings.use_iterative(size)
    if use_iterative:
        operator = local_operator_one_site(
            left_env_A[k],
            A.cores[k],
            right_env_A[k],
            size,
        )
        warm_start = x.cores[k][:, :, 0, :].reshape(-1)
        if warm_start.size != size:
            warm_start = None

        # only a callable makes the dense operator reachable; without one
        # the solve stays matrix-free however badly it converges
        explicit_fallback = None
        if settings.allow_dense_fallback:

            def explicit_fallback():
                return local_explicit_matrix_one_site(k, left_env_A, right_env_A, A)

    else:
        operator = local_explicit_matrix_one_site(k, left_env_A, right_env_A, A)
        warm_start = None
        explicit_fallback = None

    u, operator = _solve_local_system(
        operator,
        b_loc,
        overwrite_a=not preserve_operator,
        warm_start=warm_start,
        iterative_solver=settings.iterative_solver if use_iterative else None,
        local_rtol=settings.local_rtol,
        explicit_fallback=explicit_fallback,
        stats=stats,
    )
    return u, operator, b_loc


def _diagonalize_mode_blocks(
    left_env: np.ndarray, A_k: np.ndarray, right_env: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Eigenpairs of the diagonal mode blocks of a Hermitian local operator.

    The local operator restricted to one left and one right bond index is a
    ``mode`` by ``mode`` matrix. All ``r_left * r_right`` of them are
    diagonalized in ``O(r_left r_right mode^3)`` operations and
    ``O(r_left r_right mode^2)`` memory.

    Returns:
        Eigenvalues of shape (r_left, r_right, mode) and eigenvectors, as
        columns, of shape (r_left, r_right, mode, mode).
    """
    left_diagonal = np.einsum("iai->ia", left_env)
    right_diagonal = np.einsum("kbk->kb", right_env)
    # (i, a) (a, n, m, b) (k, b) -> (i, n, m, k)
    blocks = np.tensordot(left_diagonal, A_k, axes=(1, 0))
    blocks = np.tensordot(blocks, right_diagonal, axes=(3, 1))
    return np.linalg.eigh(blocks.transpose(0, 3, 1, 2))


def _mode_block_preconditioner(
    block_values: np.ndarray, block_vectors: np.ndarray, shift: float
) -> spla.LinearOperator:
    """Approximate inverse of the local operator minus ``shift``.

    Keeps the diagonal mode blocks of the operator, given by their eigenpairs
    from :func:`_diagonalize_mode_blocks` and inverts them. Shifted
    eigenvalues below a positive floor, the negative ones included, are
    replaced by it, which makes the result positive definite as LOBPCG
    requires. Rows are ordered as in :func:`local_operator_one_site`.
    """
    r_left, r_right, mode = block_values.shape
    floor = _DENOMINATOR_FLOOR * np.abs(block_values).max()
    inverses = 1.0 / np.maximum(block_values - shift, floor)[..., None]
    adjoint_vectors = block_vectors.conj().swapaxes(-1, -2)

    def matmat(vectors: np.ndarray) -> np.ndarray:
        # (i, n, k, m) -> (i, k, n, m), so that n pairs with the block rows
        block = np.asarray(vectors).reshape(r_left, mode, r_right, -1)
        block = block.transpose(0, 2, 1, 3)
        block = block_vectors @ (inverses * (adjoint_vectors @ block))
        return block.transpose(0, 2, 1, 3).reshape(r_left * mode * r_right, -1)

    return spla.LinearOperator(
        (block_values.size, block_values.size),
        matvec=lambda vec: matmat(vec).ravel(),
        matmat=matmat,
        dtype=block_vectors.dtype,
    )


def _solve_local_eigen_one_site(
    k: int,
    A: tensor_train.TensorTrain,
    left_env_A: list,
    right_env_A: list,
    start: np.ndarray,
    direct_solve_size: int,
    stats: _SweepStats,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lowest eigenpairs of the Hermitian one-site local operator at site ``k``.

    ``start`` holds one initial vector per wanted eigenpair and is indexed
    (left_bond, mode_k, right_bond, state). Problems of at most
    ``direct_solve_size`` unknowns are diagonalized as explicit matrices, the
    larger ones go to LOBPCG preconditioned by the mode blocks. A LOBPCG run
    that misses its tolerance is accepted as it stands and counted in
    ``stats``.

    Returns:
        The eigenvalues in ascending order and the orthonormal eigenvectors in
        the shape of ``start``.
    """
    n_states = start.shape[-1]
    start_vectors = start.reshape(-1, n_states)
    size = start_vectors.shape[0]

    if size <= direct_solve_size:
        values, vectors = lin.eigh(
            local_explicit_matrix_one_site(k, left_env_A, right_env_A, A),
            subset_by_index=[0, n_states - 1],
            overwrite_a=True,
            check_finite=False,
        )
        return values, vectors.reshape(start.shape)

    operator = local_operator_one_site(left_env_A[k], A.cores[k], right_env_A[k], size)
    vectors, _ = lin.qr(start_vectors, mode="economic", check_finite=False)
    image = operator.matmat(vectors)
    ritz_values, rotation = lin.eigh(vectors.conj().T @ image, check_finite=False)
    vectors, image = vectors @ rotation, image @ rotation
    # an eigenvalue lies within the residual norm of the lowest Ritz value, so
    # the shift is below the values of a poor start and close to the lowest
    # eigenvalue for a good one
    shift = ritz_values[0] - np.linalg.norm(
        image[:, 0] - ritz_values[0] * vectors[:, 0]
    )

    block_values, block_vectors = _diagonalize_mode_blocks(
        left_env_A[k], A.cores[k], right_env_A[k]
    )
    # the largest modulus of the block eigenvalues bounds the norm of the
    # operator from below
    tolerance = max(
        _LOCAL_EIGEN_RTOL * np.abs(ritz_values).max(),
        _ROUNDING_FACTOR * np.finfo(vectors.dtype).eps * np.abs(block_values).max(),
    )
    with warnings.catch_warnings():
        # LOBPCG warns about a missed tolerance, which is counted below, and
        # about its own dense solve for fewer than five unknowns per eigenpair
        warnings.simplefilter("ignore", UserWarning)
        values, vectors = spla.lobpcg(
            operator,
            vectors,
            M=_mode_block_preconditioner(block_values, block_vectors, shift),
            tol=tolerance,
            maxiter=_LOBPCG_MAX_ITERATIONS,
            largest=False,
        )
    residuals = np.linalg.norm(operator.matmat(vectors) - vectors * values, axis=0)
    # twice the tolerance, since the last orthogonalization in LOBPCG perturbs
    # vectors that met it
    stats.record_local_solve(inexact=bool(residuals.max() > 2.0 * tolerance))
    return values, vectors.reshape(start.shape)


def _local_operator_norm(
    left_env: np.ndarray, A_k: np.ndarray, right_env: np.ndarray
) -> float:
    """Frobenius norm of the one-site local operator, without forming it."""
    left_gram = np.tensordot(left_env.conj(), left_env, axes=((0, 2), (0, 2)))
    right_gram = np.tensordot(right_env.conj(), right_env, axes=((0, 2), (0, 2)))
    # (a, a') (a', n, m, b') (b, b') -> (a, n, m, b)
    weighted = np.tensordot(left_gram, A_k, axes=(1, 0))
    weighted = np.tensordot(weighted, right_gram, axes=(3, 1))
    return float(np.sqrt(max(np.vdot(A_k, weighted).real, 0.0)))


def _matched_distance(values: np.ndarray, others: np.ndarray) -> float:
    """Largest distance between two sets of numbers, matched one to one.

    Eigenvalues with equal real parts have no fixed order, so the pairs are
    those of least total distance.
    """
    distances = np.abs(values[:, None] - others)
    return float(distances[linear_sum_assignment(distances)].max())


def _lowest_invariant_subspace(
    values: np.ndarray, vectors: np.ndarray, num_eigenpairs: int, is_real: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eigenpairs of smallest real part and an orthonormal basis of their span.

    The basis is real when ``is_real`` is True. The span then contains both
    vectors of every conjugate pair, which makes it one larger than
    ``num_eigenpairs`` when only one value of the last pair is wanted.

    Returns:
        The eigenvalues, the basis and the coefficients of the eigenvectors in
        the basis.
    """
    order = np.lexsort((values.imag < 0, np.abs(values.imag), values.real))
    order = order[:num_eigenpairs]
    values, vectors = values[order], vectors[:, order]
    span = vectors
    if is_real:
        span = np.hstack(
            [vectors[:, values.imag >= 0].real, vectors[:, values.imag > 0].imag]
        )
    basis, _ = lin.qr(span, mode="economic", check_finite=False)
    return values, basis, basis.conj().T @ vectors


def _solve_local_general_eigen_one_site(
    k: int,
    A: tensor_train.TensorTrain,
    left_env_A: list,
    right_env_A: list,
    start: np.ndarray,
    num_eigenpairs: int,
    direct_solve_size: int,
    stats: _SweepStats,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eigenpairs of smallest real part of a general one-site local operator.

    ``start`` is indexed (left_bond, mode_k, right_bond, state). Problems of at
    most ``direct_solve_size`` unknowns are diagonalized as explicit matrices,
    the larger ones go to ARPACK. An ARPACK run that does not converge is
    counted in ``stats`` and returns the eigenpairs in the span of ``start``.

    These are also returned when the span is nearly invariant under the local
    operator and an eigenvalue found by the solve is further from them than
    the residual of the span. The projection of a non-Hermitian operator can
    have eigenvalues below those of the operator, which would otherwise
    replace the states that were found.

    Returns:
        The eigenvalues in ascending order of the real parts, an orthonormal
        basis indexed as ``start`` and the coefficients of the eigenvectors in
        it. The basis is real for real operators and starts.
    """
    shape = start.shape[:3]
    size = int(np.prod(shape))
    environments = left_env_A[k], A.cores[k], right_env_A[k]
    is_real = not any(np.iscomplexobj(array) for array in (*environments, start))
    # ARPACK finds at most size - 2 eigenpairs and is asked for one more than
    # wanted, which completes a conjugate pair
    explicit = size <= max(direct_solve_size, num_eigenpairs + 2)
    if explicit:
        operator = local_explicit_matrix_one_site(k, left_env_A, right_env_A, A)
    else:
        operator = local_operator_one_site(*environments, size)

    basis, _ = lin.qr(start.reshape(size, -1), mode="economic", check_finite=False)
    image = operator @ basis
    projected = basis.conj().T @ image
    residual = lin.norm(image - basis @ projected)
    start_values, start_vectors = lin.eig(projected, check_finite=False)
    of_start = _lowest_invariant_subspace(
        start_values, basis @ start_vectors, num_eigenpairs, is_real
    )
    if explicit:
        values, vectors = lin.eig(operator, check_finite=False)
    else:
        try:
            values, vectors = spla.eigs(
                operator,
                num_eigenpairs + 1,
                which="SR",
                v0=basis.sum(axis=1),
                ncv=min(size, max(_ARPACK_BASIS_SIZE, 2 * num_eigenpairs + 3)),
                tol=_GENERAL_EIGEN_RTOL,
                maxiter=_ARPACK_MAX_RESTARTS,
            )
            stats.record_local_solve()
        except spla.ArpackNoConvergence:
            stats.record_local_solve(inexact=True)
            values = None

    solved = of_start
    if values is not None:
        solved = _lowest_invariant_subspace(values, vectors, num_eigenpairs, is_real)
        if residual <= _INVARIANT_RTOL * _local_operator_norm(*environments):
            if _matched_distance(solved[0], of_start[0]) > residual:
                solved = of_start
    values, basis, coefficients = solved
    return values, basis.reshape(*shape, -1), coefficients


def _shift_center_right(x: tensor_train.TensorTrain, k: int, core: np.ndarray) -> None:
    """Store ``core`` at site ``k`` left-orthogonal, centre moving to ``k + 1``.

    The QR factor is absorbed by the right neighbour, so the represented
    tensor is unchanged. ``core`` is indexed (left_bond, mode, right_bond).
    """
    mode = core.shape[1]
    Q, R = lin.qr(core.reshape(-1, core.shape[-1]), mode="economic")
    new_bond = Q.shape[1]
    x.cores[k] = Q.reshape(core.shape[0], mode, 1, new_bond)
    x.cores[k + 1] = _multiply_left(R, x.cores[k + 1])
    x.bonds[k + 1] = new_bond
    x.orth_center = k + 1


def _shift_center_left(x: tensor_train.TensorTrain, k: int, core: np.ndarray) -> None:
    """Store ``core`` at site ``k`` right-orthogonal, centre moving to ``k - 1``.

    Mirror of :func:`_shift_center_right`: the triangular factor is absorbed
    by the left neighbour, leaving the represented tensor unchanged.
    """
    mode = core.shape[1]
    right_bond = core.shape[-1]
    Q, R = lin.qr(core.reshape(core.shape[0], -1).T, mode="economic")
    new_bond = Q.shape[1]
    x.cores[k] = Q.T.reshape(new_bond, mode, 1, right_bond)
    x.cores[k - 1] = _multiply_right(x.cores[k - 1], R.T)
    x.bonds[k] = new_bond
    x.orth_center = k - 1
