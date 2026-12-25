# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Alternating Minimal Energy (AMEn) eigensolver on tensor trains.

The wanted eigenvectors share all cores but one. That core, the centre,
carries an extra index over the states and moves along the train. At each site
the operator is projected onto the shared orthogonal cores. The lowest
eigenpairs of the projection become the new centre and an SVD moves the state
index to the neighbour. The highest eigenpairs of ``A`` are the lowest ones of
``-A`` with the sign of the eigenvalues changed.

The projection of a Hermitian operator is Hermitian, whatever the cores of its
train. Its eigenvalues are upper bounds of those of the operator and every
exact local solve lowers their sum. A general operator is ordered by the real
parts of its eigenvalues. Its projections have no such bound, and the states
of the centre form an orthonormal basis of the span of the eigenvectors, which
are not orthogonal themselves.

The SVD truncates the bond dimensions. The enrichment raises them, as in
:func:`~ttnumpy.amen`: a separate low-rank train follows the residual of all
states, and its projection widens each core before the centre moves on. This
leaves the states unchanged and gives the next local problem more unknowns.
Without the enrichment and with one state the bonds cannot grow. With several
states the SVD can raise them too, since its matrix has the right bond times
the number of states as columns.

Cost, for ``n`` sites of mode size ``d``, ``K`` states, bond dimension ``r`` of
the shared cores (enrichment included), operator bond dimension ``R`` and
residual bond dimension ``k`` (``kickrank``). A sweep visits every site twice.
The local problem at a site has ``N = r^2 d`` unknowns.

- Local solve: on the explicit matrix, used up to ``direct_solve_size``
  unknowns, ``O(r^4 d^2 R + r^2 d^2 R^2)`` to build it, ``O(N^3)`` to
  diagonalize it and ``O(N^2)`` memory. Matrix-free for a Hermitian operator,
  ``O(K (r^3 d R + r^2 d^2 R^2) + K^2 N)`` per LOBPCG iteration, plus
  ``O(r^2 d^3)`` operations and ``O(r^2 d^2)`` memory for the preconditioner.
  Matrix-free for a general one, ``O(r^3 d R + r^2 d^2 R^2)`` per ARPACK
  product, without a preconditioner, and ``O(N)`` memory for each of its 60
  or more vectors.
- Residual core and enrichment: ``O(K (r^3 d R + r^2 d^2 R^2))``, as one
  application of the local operator to the states, and SVDs of an ``r d`` by
  ``k K`` and a ``k d`` by ``k K`` matrix.
- Truncation: an SVD of a ``r d`` by ``r K`` matrix.
- Environment updates: ``O(r^3 d R + r^2 d^2 R^2)`` per site for the operator
  and ``O(k (r^2 d R + r d^2 R^2 + k r d R))`` for the residual. The
  environments of all sites hold ``O(n (r^2 R + k r R))`` numbers.
- Residuals at the end, with ``return_info=True`` or ``residual_tol``: ``O(n d (r R)^3)`` for each
  state.

References:
- Dolgov, Khoromskij, Oseledets & Savostyanov, "Computation of extreme
  eigenvalues in higher dimensions using block tensor train format", Comput.
  Phys. Commun. 185(4), 2014, https://doi.org/10.1016/j.cpc.2013.12.017.
- Kressner, Steinlechner & Uschmajew, "Low-rank tensor methods with subspace
  correction for symmetric eigenvalue problems", SIAM J. Sci. Comput. 36(5),
  2014, https://doi.org/10.1137/130949919.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Tuple, Union

import numpy as np
import scipy.linalg as lin

from ttnumpy import tensor_train
from ttnumpy.logger_config import PACKAGE_LOGGER_NAME
from ttnumpy.solvers.amen import init_residual_train
from ttnumpy.solvers.common import (
    StopReason,
    _svd_truncation_rank,
    _SweepStats,
    prepare_left_environment,
    prepare_right_environment,
)
from ttnumpy.solvers.one_site import (
    _ROUNDING_FACTOR,
    _local_operator_norm,
    _solve_local_eigen_one_site,
    _solve_local_general_eigen_one_site,
    _matched_distance,
)

logger = logging.getLogger(PACKAGE_LOGGER_NAME)

# Largest norm of the anti-Hermitian part times two, relative to the norm of
# the operator, that is attributed to rounding.
_HERMITIAN_RTOL = 1e-10


@dataclass
class EigenInfo:
    """Convergence information collected during a TT eigensolve."""

    #: Largest change of an eigenvalue in each sweep after the first, relative
    #: to the largest modulus of the eigenvalues. Not a bound on their error.
    eigenvalue_changes: List[float] = field(default_factory=list)
    #: Relative residual ``||A x - w x||_2 / operator_norm`` of each returned
    #: pair. For a Hermitian ``A`` some eigenvalue lies within ``||A x - w x||_2``
    #: of ``w``. For a general one it can be further away.
    residuals: List[float] = field(default_factory=list)
    #: ``||A||_F`` divided by the square root of the number of rows, which is
    #: the root mean square of the singular values of ``A``. The spectral norm
    #: is at least as large.
    operator_norm: float = 0.0
    #: Maximum bond dimension of the shared cores after each sweep.
    max_bonds: List[int] = field(default_factory=list)
    #: Number of sweeps performed.
    num_sweeps_run: int = 0
    #: Why the iteration ended (see :class:`~ttnumpy.StopReason`).
    stop_reason: StopReason = StopReason.MAX_SWEEPS
    #: Iterative local solves over the whole run.
    local_solves: int = 0
    #: Iterative local solves that missed their tolerance. With a Hermitian
    #: operator they were accepted as they stood. With a general one the states
    #: of the start were kept.
    local_inexact: int = 0

    @property
    def converged(self) -> bool:
        """Whether the eigenvalues settled and residual_tol was reached."""
        return self.stop_reason == StopReason.CONVERGED


def _validate_eigen_inputs(
    A: tensor_train.TensorTrain,
    num_eigenpairs: int,
    which: str,
    hermitian: bool,
    x0: Optional[tensor_train.TensorTrain],
    kickrank: int,
    max_rank: Optional[int],
    max_sweeps: int,
    eigenvalue_tol: float,
    residual_tol: Optional[float],
) -> None:
    """Check the arguments of :func:`amen_eig`."""
    if not A.is_ttm():
        raise tensor_train.WrongTTType("Matrix A must be a TTM, not a TensorTrain.")
    if A.row_modes != A.col_modes:
        raise tensor_train.DimensionMismatch(
            f"Eigensolver requires a square operator, got row modes {A.row_modes} "
            f"and column modes {A.col_modes}"
        )
    if which not in ("lowest", "highest"):
        raise ValueError(f"which must be 'lowest' or 'highest', got {which!r}")
    if kickrank < 0:
        raise ValueError(f"kickrank must not be negative, got {kickrank}")
    if max_sweeps <= 0:
        raise ValueError(f"max_sweeps must be a positive integer, got {max_sweeps}")
    if eigenvalue_tol <= 0.0:
        raise ValueError(f"eigenvalue_tol must be positive, got {eigenvalue_tol}")
    if residual_tol is not None and residual_tol <= 0.0:
        raise ValueError(f"residual_tol must be positive, got {residual_tol}")

    # Python integers, since the product overflows int64 on long trains
    size = 1
    for mode in A.row_modes:
        size *= int(mode)
    if not 1 <= num_eigenpairs <= size:
        raise ValueError(
            f"num_eigenpairs must be between 1 and the size {size} of A, "
            f"got {num_eigenpairs}"
        )
    # a centre at either end of the train has mode * bond entries per state
    if max_rank is not None and max_rank * min(A.row_modes) < num_eigenpairs:
        raise ValueError(
            f"max_rank={max_rank} leaves fewer than num_eigenpairs="
            f"{num_eigenpairs} unknowns in a core of mode {min(A.row_modes)}"
        )

    if x0 is not None:
        if x0.is_ttm():
            raise tensor_train.WrongTTType(
                "Initial guess x0 must be a TensorTrain, not a TTM."
            )
        if x0.row_modes != A.col_modes:
            raise tensor_train.DimensionMismatch(
                f"Column modes of A must match physical dimensions of x0: "
                f"{A.col_modes} != {x0.row_modes}"
            )

    if not hermitian:
        return
    asymmetry = (A - A.transpose(conjugate=True)).tt_norm()
    if asymmetry > _HERMITIAN_RTOL * A.tt_norm():
        raise ValueError(
            "hermitian=True requires a Hermitian A, but ||A - A^H||_F / ||A||_F is "
            f"{asymmetry / A.tt_norm():.1e}"
        )


def _reverse_sites(train: tensor_train.TensorTrain) -> tensor_train.TensorTrain:
    """The same tensor or operator with its sites in reverse order."""
    return tensor_train.TensorTrain(
        [core.transpose(3, 1, 2, 0) for core in reversed(train.cores)]
    )


def _apply_left(
    left_env: np.ndarray, A_k: np.ndarray, centre: np.ndarray
) -> np.ndarray:
    """Image of ``centre`` without the right environment.

    The environment is indexed (state_bond, operator_bond, frame_bond) and the
    result (frame_bond, right_bond, state, mode, operator_bond).
    """
    # (i, a, f) (i, m, k, s) -> (a, f, m, k, s)
    step = np.tensordot(left_env, centre, axes=(0, 0))
    # (a, f, m, k, s) (a, n, m, b) -> (f, k, s, n, b)
    return np.tensordot(step, A_k, axes=((0, 2), (0, 2)))


def _apply_right(half_image: np.ndarray, right_env: np.ndarray) -> np.ndarray:
    """Complete a result of :func:`_apply_left`, indexed as the centre."""
    # (f, k, s, n, b) (k, b, g) -> (f, s, n, g)
    image = np.tensordot(half_image, right_env, axes=((1, 4), (0, 1)))
    return image.transpose(0, 2, 3, 1)


class _ResidualTrain:
    """Train ``z`` that approximates the residuals of all states together.

    With the states as the columns of ``X`` the residual is ``A X - X T``,
    where ``T = X^H A X``. It is zero exactly when the span of the states is
    invariant under ``A``. Each core of ``z`` holds the leading left singular
    vectors of the residual projected onto the other cores.
    """

    def __init__(
        self,
        A: tensor_train.TensorTrain,
        x: tensor_train.TensorTrain,
        kickrank: int,
        seed: np.random.Generator,
    ) -> None:
        n_cores = len(x)
        self.kickrank = kickrank
        self.z = init_residual_train(x, kickrank, seed=seed)
        # projections of A x and of x onto the frames of z
        self.left_image = [None] * n_cores
        self.left_overlap = [None] * n_cores
        self.right_image = [None] * n_cores
        self.right_overlap = [None] * n_cores
        for k in range(n_cores - 1, -1, -1):
            prepare_right_environment(k, self.right_image, self.z, x, A)
            prepare_right_environment(k, self.right_overlap, self.z, x)

    def prepare_left(
        self, k: int, A: tensor_train.TensorTrain, x: tensor_train.TensorTrain
    ) -> None:
        """Extend the left environments to site ``k``."""
        prepare_left_environment(k, self.left_image, self.z, x, A)
        prepare_left_environment(k, self.left_overlap, self.z, x)

    def update(
        self,
        k: int,
        A_k: np.ndarray,
        centre: np.ndarray,
        left_env: np.ndarray,
        right_env: np.ndarray,
    ) -> np.ndarray:
        """Replace core ``k`` of ``z`` and return the residual for enrichment.

        Args:
            k: Site of the centre.
            A_k: Core of the operator there.
            centre: Orthonormal states, (left_bond, mode, right_bond, state).
            left_env: Left environment of the operator in the frames of x.
            right_env: Right environment of the operator in the frames of x.

        Returns:
            The residual in the left frame of ``x`` and the right frame of
            ``z``, as a matrix with ``left_bond * mode`` rows.
        """
        n_states = centre.shape[3]
        half_image = _apply_left(left_env, A_k, centre)
        image = _apply_right(half_image, right_env)
        states = centre.reshape(-1, n_states)
        projected = states.conj().T @ image.reshape(-1, n_states)
        # X T with the right frame of z: (i, m, k, t) (k, g) -> (i, m, t, g)
        product = np.tensordot(centre @ projected, self.right_overlap[k], axes=(2, 0))
        product = product.transpose(0, 1, 3, 2)

        residual = _apply_right(half_image, self.right_image[k]) - product
        core = _apply_right(
            _apply_left(self.left_image[k], A_k, centre), self.right_image[k]
        )
        core = core - np.tensordot(self.left_overlap[k], product, axes=(0, 0))
        z_left, mode = core.shape[:2]
        U, _, _ = lin.svd(
            core.reshape(z_left * mode, -1),
            full_matrices=False,
            check_finite=False,
            lapack_driver="gesvd",
        )
        self.z.cores[k] = U[:, : self.kickrank].reshape(z_left, mode, 1, -1)
        return residual.reshape(centre.shape[0] * mode, -1)

    def reverse(self) -> None:
        """Turn to the reversed sites after a half-sweep."""
        # the last core is replaced before it is used
        last = self.z.cores[-1]
        self.z.cores[-1] = np.zeros((self.z.cores[-2].shape[3], *last.shape[1:]))
        self.z = _reverse_sites(self.z)
        self.right_image = self.left_image[::-1]
        self.right_overlap = self.left_overlap[::-1]
        self.left_image = [None] * len(self.z)
        self.left_overlap = [None] * len(self.z)


def _append_directions(
    U: np.ndarray, residual: np.ndarray, max_directions: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Orthonormal columns that span ``U`` and the leading part of ``residual``.

    At most ``max_directions`` left singular vectors of the part of
    ``residual`` orthogonal to ``U`` are added.

    Returns:
        The columns and the coefficients of ``U`` in them.
    """
    residual = residual - U @ (U.conj().T @ residual)
    # gesdd can fail to converge on a residual close to rounding level
    directions, _, _ = lin.svd(
        residual, full_matrices=False, check_finite=False, lapack_driver="gesvd"
    )
    # a residual at rounding level gives directions that overlap with U
    Q, R = lin.qr(
        np.hstack([U, directions[:, :max_directions]]),
        mode="economic",
        check_finite=False,
    )
    return Q, R[:, : U.shape[1]]


def _half_sweep(
    A: tensor_train.TensorTrain,
    x: tensor_train.TensorTrain,
    centre: np.ndarray,
    right_env: List[np.ndarray],
    residual_train: Optional[_ResidualTrain],
    num_eigenpairs: int,
    hermitian: bool,
    error_threshold: float,
    max_rank: Optional[int],
    direct_solve_size: int,
    stats: _SweepStats,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    """Solve the local problems from the first site to the last.

    Args:
        A: Operator.
        x: Train whose cores are right-orthogonal from the second on. They are
            replaced by left-orthogonal ones up to the last but one. The first
            core on entry and the last on return are not used.
        centre: Core of the first site, (1, mode, right_bond, state).
        right_env: Right environments of all sites.
        residual_train: Residual for the enrichment. None leaves it out.
        num_eigenpairs: Number of eigenpairs.
        hermitian: Whether the operator is Hermitian.
        error_threshold: Relative cutoff of the singular values.
        max_rank: Cap on the bond dimensions.
        direct_solve_size: Largest local problem solved as an explicit matrix.
        stats: Counters of the sweep.

    Returns:
        The eigenvalues at the last site, the centre there, the coefficients
        of the eigenvectors in the states of the centre and the left
        environments of all sites.
    """
    n_cores = len(x)
    left_env = [None] * n_cores
    coefficients = np.eye(num_eigenpairs)
    for k in range(n_cores):
        prepare_left_environment(k, left_env, x, x, A)
        if residual_train is not None:
            residual_train.prepare_left(k, A, x)
        if hermitian:
            values, centre = _solve_local_eigen_one_site(
                k, A, left_env, right_env, centre, direct_solve_size, stats
            )
        else:
            values, centre, coefficients = _solve_local_general_eigen_one_site(
                k,
                A,
                left_env,
                right_env,
                centre,
                num_eigenpairs,
                direct_solve_size,
                stats,
            )
        if k == n_cores - 1:
            break

        r_left, mode, r_right, n_states = centre.shape
        if residual_train is not None:
            residual = residual_train.update(
                k, A.cores[k], centre, left_env[k], right_env[k]
            )
        U, S, Vh = lin.svd(
            centre.reshape(r_left * mode, r_right * n_states),
            full_matrices=False,
            check_finite=False,
            lapack_driver="gesvd",
        )
        rank, capped = _svd_truncation_rank(S, error_threshold, max_rank)
        stats.record_rank(capped)
        U, carry = U[:, :rank], S[:rank, None] * Vh[:rank]
        if residual_train is not None:
            free = min(r_left * mode, max_rank or r_left * mode) - rank
            U, coordinates = _append_directions(
                U, residual, min(residual_train.kickrank, free)
            )
            carry = coordinates @ carry
        x.cores[k] = U.reshape(r_left, mode, 1, -1)
        carry = carry.reshape(-1, r_right, n_states)
        # (a, r, s) (r, n, c) -> (a, s, n, c) -> (a, n, c, s)
        centre = np.tensordot(carry, x.cores[k + 1][:, :, 0, :], axes=(1, 0))
        centre = centre.transpose(0, 2, 3, 1)
    return values, centre, coefficients, left_env


def _record_eigenvalues(
    info: EigenInfo,
    values: np.ndarray,
    previous: Optional[np.ndarray],
    eigenvalue_tol: float,
    hermitian: bool,
    all_solved: bool,
    rounding: float,
) -> bool:
    """Record the change of the eigenvalues. True means that they settled.

    Moduli up to ``rounding`` are not resolved, so eigenvalues that all stay
    below it, as those of a zero eigenvalue do, count as unchanged. With a
    general operator they do not settle in a sweep in which a local solve
    failed, so that ``all_solved`` is False.
    """
    if previous is None:
        return False
    scale = np.abs(values).max()
    if hermitian:
        change = np.abs(values - previous).max()
    else:
        change = _matched_distance(values, previous)
    if max(scale, np.abs(previous).max()) <= rounding:
        change = 0.0
    info.eigenvalue_changes.append(float(change / scale) if scale > 0.0 else 0.0)
    if change <= eigenvalue_tol * scale and (hermitian or all_solved):
        return True
    # exact local solves lower the sum in every step, so a sum that does not
    # fall is at the level of the rounding or truncation errors
    return bool(hermitian and values.sum() >= previous.sum())


def _root_mean_square(A: tensor_train.TensorTrain) -> float:
    """Root mean square of the singular values of a square operator."""
    # scaling the cores keeps the norm of a long train within range
    scaled = [core / np.sqrt(core.shape[1]) for core in A.cores]
    return tensor_train.TensorTrain(scaled).tt_norm()


def _relative_residuals(
    A: tensor_train.TensorTrain,
    values: np.ndarray,
    eigenvectors: List[tensor_train.TensorTrain],
    operator_norm: float,
) -> List[float]:
    """``||A x - w x||_2 / operator_norm`` of each pair, absolute for norm zero."""
    return [
        float((A.dot(x) - x.multiply(value.item())).tt_norm()) / (operator_norm or 1.0)
        for value, x in zip(values, eigenvectors)
    ]


def amen_eig(
    A: tensor_train.TensorTrain,
    num_eigenpairs: int = 1,
    which: Literal["lowest", "highest"] = "lowest",
    hermitian: bool = False,
    x0: Optional[tensor_train.TensorTrain] = None,
    kickrank: int = 4,
    error_threshold: float = 1e-7,
    max_rank: Optional[int] = None,
    max_sweeps: int = 20,
    eigenvalue_tol: float = 1e-8,
    residual_tol: Optional[float] = None,
    direct_solve_size: int = 500,
    return_info: bool = False,
    seed: Optional[int] = None,
) -> Union[
    Tuple[np.ndarray, List[tensor_train.TensorTrain]],
    Tuple[np.ndarray, List[tensor_train.TensorTrain], EigenInfo],
]:
    """Lowest or highest eigenpairs of an operator in TTM format.

    Sweeps over the sites and solves at each one the eigenproblem projected
    onto the cores that all eigenvectors share. Each solved core is truncated
    and then widened with a low-rank approximation of the residuals, so the
    bond dimensions adapt.

    Args:
        A: Square operator in TTM format.
        num_eigenpairs: Number of eigenpairs, counted with multiplicity.
        which: End of the spectrum. The order is that of the real parts, sign
            included, not of the moduli.
        hermitian: Declare A Hermitian, which is checked. The eigenvalues are
            then real, the eigenvectors orthonormal and the larger local
            problems preconditioned. With False, bond dimensions too small for
            the eigenvectors can give values that settle but are not
            eigenvalues of A. Their residuals are large.
        x0: Initial guess in TT format, shared by all states. Defaults to a
            random train of bond dimension ``num_eigenpairs``.
        kickrank: Bond dimension of the residual train, and the largest number
            of directions added to a bond at each step. With 0 there is no
            enrichment, and with one eigenpair the bond dimensions of ``x0``
            then bound those of the result.
        error_threshold: Relative SVD cutoff for the truncation of each solved
            core. Singular values below ``error_threshold * sigma_1`` are
            dropped.
        max_rank: Hard cap on the bond dimensions of the shared cores. The
            enrichment fills only what the truncated core leaves below it.
            None leaves them unbounded.
        max_sweeps: Maximum number of sweeps.
        eigenvalue_tol: The eigenvalues have settled, and the run stops, when
            none of them changed in a sweep by more than ``eigenvalue_tol``
            times their largest modulus. Compares two sweeps, so at least two
            are run. This is not a bound on the error of the eigenvalues. With
            ``hermitian=True`` they have also settled when their sum no longer
            falls (rises for ``"highest"``). When all wanted eigenvalues are
            zero, the run stops once they are at the level of rounding errors.
            Truncation errors can keep them above it until ``max_sweeps``.
            Adding a multiple of the identity to ``A`` gives a nonzero scale.
        residual_tol: Bound on ``||A x - w x||_2`` of every eigenpair, relative
            to the root mean square of the singular values of ``A``
            (``EigenInfo.operator_norm``). It is tested once the eigenvalues
            have settled. A run that meets it ends as
            :data:`~ttnumpy.StopReason.CONVERGED`, any other settled run as
            :data:`~ttnumpy.StopReason.STAGNATED`, with a warning if the bound
            was missed. A small residual does not show that the eigenvalue is
            the lowest or highest one. None skips the test.
        direct_solve_size: Local problems with at most this many unknowns are
            solved as explicit matrices. The larger ones are solved
            iteratively. An iterative solve that misses its tolerance leaves
            an error of high rank, which raises the bond dimensions. With
            ``hermitian=False`` it keeps the previous states. These solves have
            no preconditioner then and fail more often on fine grids, where
            explicit matrices do not.
        return_info: If True, also return an :class:`EigenInfo`.
        seed: Seed for the random part of the start and for the residual train.

    Returns:
        The eigenvalues and the list of eigenvectors, followed by the
        :class:`EigenInfo` if ``return_info`` is True. The eigenvalues ascend
        for ``"lowest"`` and descend for ``"highest"``, so the first is the end
        of the spectrum. The eigenvectors have unit norm. With
        ``hermitian=False`` eigenvalues and eigenvectors are complex, and the
        eigenvectors are not orthogonal in general. Every eigenvector has the
        bond dimensions of the shared cores, which
        :meth:`~ttnumpy.TensorTrain.truncate` can reduce.

    Raises:
        ValueError: If ``A`` is not Hermitian with ``hermitian=True``, or
            ``num_eigenpairs``, ``which``, ``kickrank``, ``max_rank``,
            ``max_sweeps``, ``eigenvalue_tol``, ``residual_tol`` or the first
            bond of ``x0`` is out of range.
        WrongTTType: If ``A`` is not a TTM or ``x0`` is one.
        DimensionMismatch: If ``A`` is not square or does not match ``x0``.

    Example:
        The three lowest states of a Hermitian operator::

            values, vectors, info = amen_eig(
                A, 3, hermitian=True, residual_tol=1e-5, return_info=True, seed=0
            )
            print(info.stop_reason, values, info.residuals)

    Reference:
        Dolgov, Khoromskij, Oseledets & Savostyanov, Comput. Phys. Commun.
        185(4), 2014, https://doi.org/10.1016/j.cpc.2013.12.017.
    """
    _validate_eigen_inputs(
        A,
        num_eigenpairs,
        which,
        hermitian,
        x0,
        kickrank,
        max_rank,
        max_sweeps,
        eigenvalue_tol,
        residual_tol,
    )

    rng = np.random.default_rng(seed)
    if x0 is None:
        x0 = tensor_train.rand(A.row_modes, ranks=num_eigenpairs, seed=rng)
    x = x0.orthonormalize(canonical="right")
    first_core = x.cores[0][:, :, 0, :]
    if first_core.size < num_eigenpairs:
        raise ValueError(
            f"The first core of x0 has {first_core.size} entries after "
            f"orthogonalization, fewer than num_eigenpairs={num_eigenpairs}"
        )
    centre = rng.standard_normal(first_core.shape + (num_eigenpairs,))
    centre = centre.astype(np.result_type(centre, first_core))
    centre[..., 0] = first_core

    # the sweeps find the lowest eigenpairs of sign * A
    sign = 1.0 if which == "lowest" else -1.0
    signed_A = A if which == "lowest" else -A
    n_cores = len(A)
    operators = (signed_A, _reverse_sites(signed_A))
    right_env = [None] * n_cores
    for k in range(n_cores - 1, -1, -1):
        prepare_right_environment(k, right_env, x, x, signed_A)
    residual_train = None
    if kickrank > 0:
        residual_train = _ResidualTrain(signed_A, x, kickrank, rng)

    info = EigenInfo()
    settled = False
    stats = _SweepStats(max_rank=max_rank)
    values = None
    for sweep in range(max_sweeps):
        previous = values
        # the backward half-sweep is a forward one over the reversed sites,
        # where the left environments become the right ones
        for operator in operators:
            values, centre, coefficients, left_env = _half_sweep(
                operator,
                x,
                centre,
                right_env,
                residual_train,
                num_eigenpairs,
                hermitian,
                error_threshold,
                max_rank,
                direct_solve_size,
                stats,
            )
            right_env = left_env[::-1]
            if residual_train is not None:
                residual_train.reverse()
            centre = centre.transpose(2, 1, 0, 3)
            x.cores[-1] = centre[..., 0].transpose(2, 1, 0)[:, :, None, :]
            x = _reverse_sites(x)

        norm = _local_operator_norm(
            left_env[-1], operator.cores[-1], np.ones((1, 1, 1))
        )
        info.num_sweeps_run = sweep + 1
        info.max_bonds.append(max(x.bonds))
        info.local_solves += stats.local_solves
        info.local_inexact += stats.local_inexact
        settled = _record_eigenvalues(
            info,
            values,
            previous,
            eigenvalue_tol,
            hermitian,
            all_solved=stats.local_inexact == 0,
            rounding=_ROUNDING_FACTOR * np.finfo(float).eps * norm,
        )
        logger.debug(
            "AMEn eigensolver sweep %d/%d: eigenvalues %s, max bond %d, "
            "%d/%d rank decisions capped, %d/%d iterative local solves inexact",
            sweep + 1,
            max_sweeps,
            sign * values,
            info.max_bonds[-1],
            stats.rank_capped,
            stats.rank_decisions,
            stats.local_inexact,
            stats.local_solves,
        )
        stats.clear()
        if settled:
            info.stop_reason = StopReason.STAGNATED
            break
    else:
        logger.warning(
            "AMEn eigensolver did not reach eigenvalue_tol %.1e after %d sweep(s), "
            "last relative change %s",
            eigenvalue_tol,
            info.num_sweeps_run,
            f"{info.eigenvalue_changes[-1]:.1e}" if info.eigenvalue_changes else "-",
        )

    values = sign * values
    centre = centre @ coefficients
    eigenvectors = []
    for state in range(num_eigenpairs):
        cores = [centre[:, :, None, :, state], *x.cores[1:]]
        eigenvector = tensor_train.TensorTrain([core.copy() for core in cores])
        eigenvector.orth_center = 0
        eigenvectors.append(eigenvector)

    if return_info or residual_tol is not None:
        info.operator_norm = _root_mean_square(A)
        info.residuals = _relative_residuals(
            A, values, eigenvectors, info.operator_norm
        )
    if settled and residual_tol is not None:
        if max(info.residuals) <= residual_tol:
            info.stop_reason = StopReason.CONVERGED
        else:
            logger.warning(
                "AMEn eigensolver did not reach residual_tol %.1e after %d "
                "sweep(s), largest relative residual %.1e",
                residual_tol,
                info.num_sweeps_run,
                max(info.residuals),
            )
    if return_info:
        return values, eigenvectors, info
    return values, eigenvectors
