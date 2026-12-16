# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Partial rank-revealing LU decomposition with complete pivoting.

The decomposition writes a matrix as ``L D U`` truncated at rank ``k``.
Truncated there it equals the cross interpolation
``A(:, J) A(I, J)^-1 A(I, :)`` over the selected rows ``I`` and columns
``J``, without forming or inverting ``A(I, J)``.

:func:`prrlu` searches the whole Schur complement for each pivot.
:func:`rook_prrlu` samples the matrix one row or column at a time and takes
rook pivots, each the largest modulus of both its row and its column.

Reference:
    Y. Núñez Fernández et al., Learning tensor networks with tensor cross
    interpolation: new algorithms and libraries, SciPost Phys. 18, 104
    (2025), Sec. 3.3.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Shape of a lazily sampled matrix, called with row indices and column
#: indices and returning the block of the matrix at them.
MatrixSampler = Callable[[Sequence[int], Sequence[int]], np.ndarray]


@dataclass(frozen=True, eq=False)
class PrrLuResult:
    """Truncated LU factorization of a matrix, with the pivots it selected.

    ``lower @ diag(diagonal) @ upper`` is the rank-``k`` approximation of the
    factorized matrix and reproduces it exactly on the pivot rows and columns.
    """

    #: Unit-lower-trapezoidal factor of shape (rows, rank). Rows are indexed
    #: as in the factorized matrix, not in pivot order.
    lower: np.ndarray
    #: Pivot values, in the order the elimination selected them.
    diagonal: np.ndarray
    #: Unit-upper-trapezoidal factor of shape (rank, columns). Columns are
    #: indexed as in the factorized matrix, not in pivot order.
    upper: np.ndarray
    #: Indices of the pivot rows, in selection order.
    row_pivots: np.ndarray
    #: Indices of the pivot columns, in selection order.
    col_pivots: np.ndarray
    #: Largest modulus remaining in the Schur complement. For
    #: :func:`rook_prrlu`, largest on the rows and columns it sampled.
    pivot_error: float

    @property
    def rank(self) -> int:
        """Number of pivots selected."""
        return int(self.diagonal.size)

    def reconstruct(self) -> np.ndarray:
        """Rank-``k`` approximation of the factorized matrix."""
        return (self.lower * self.diagonal) @ self.upper


def _validate_stops(tolerance: float, max_rank: Optional[int]) -> None:
    """Reject a negative or NaN tolerance and a max_rank below 1."""
    if tolerance < 0.0 or np.isnan(tolerance):
        raise ValueError(f"tolerance must be non-negative; got {tolerance}.")
    if max_rank is not None and max_rank <= 0:
        raise ValueError(f"max_rank must be a positive integer; got {max_rank}.")


def _eliminate(
    work: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    max_steps: int,
    tolerance: float,
) -> int:
    """Run Gaussian elimination with complete pivoting, in place.

    Each pivot is swapped to the leading position as it is selected.

    Args:
        work: Array to eliminate, modified in place.
        rows: Original index of each row, permuted in place.
        cols: Original index of each column, permuted in place.
        max_steps: Largest number of pivots to take.
        tolerance: Absolute threshold at or below which a pivot is refused.

    Returns:
        int: Number of pivots taken.
    """
    rank = 0
    for step in range(max_steps):
        remaining = np.abs(work[step:, step:])
        row, col = divmod(int(np.argmax(remaining)), remaining.shape[1])
        if remaining[row, col] <= tolerance:
            break
        row += step
        col += step

        work[[step, row], :] = work[[row, step], :]
        rows[[step, row]] = rows[[row, step]]
        work[:, [step, col]] = work[:, [col, step]]
        cols[[step, col]] = cols[[col, step]]

        work[step + 1 :, step] /= work[step, step]
        work[step + 1 :, step + 1 :] -= np.outer(
            work[step + 1 :, step], work[step, step + 1 :]
        )
        rank = step + 1
    return rank


def _assemble_factors(
    work: np.ndarray, rows: np.ndarray, cols: np.ndarray, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split an eliminated array into ``L``, ``D`` and ``U``.

    Args:
        work: Array left by the elimination, in pivot order.
        rows: Original index of each row of ``work``.
        cols: Original index of each column of ``work``.
        rank: Number of pivots taken.

    Returns:
        tuple: The lower, diagonal and upper factors, with rows and columns
        back in the order of the factorized matrix.
    """
    diagonal = np.diag(work)[:rank].copy()
    lower = np.tril(work[:, :rank])
    np.fill_diagonal(lower, 1.0)
    upper = np.triu(work[:rank, :]) / diagonal[:, np.newaxis] if rank else work[:0, :]

    ordered_lower = np.zeros_like(lower)
    ordered_lower[rows] = lower
    ordered_upper = np.zeros_like(upper)
    ordered_upper[:, cols] = upper
    return ordered_lower, diagonal, ordered_upper


def prrlu(
    matrix: np.ndarray,
    tolerance: float = 0.0,
    max_rank: Optional[int] = None,
) -> PrrLuResult:
    """Factorize a matrix by Gaussian elimination with complete pivoting.

    Elimination stops once the largest modulus left in the Schur complement
    falls to ``tolerance``, or once ``max_rank`` pivots have been taken.

    A tolerance below the rounding level of ``matrix``,
    ``min(matrix.shape) * eps * max|matrix|`` with ``eps`` the machine epsilon
    of its dtype, is raised to that level, so ``0.0`` refuses only pivots at
    rounding noise.

    Args:
        matrix: Two-dimensional array to factorize.
        tolerance: Absolute threshold on the largest modulus of the Schur
            complement, not normalized by the entries of ``matrix``.
        max_rank: Upper bound on the number of pivots.

    Raises:
        ValueError: If matrix is not two-dimensional, tolerance is negative
            or NaN, or max_rank is not a positive integer.

    Returns:
        PrrLuResult: The factors, the pivot indices and the pivot error.
    """
    array = np.asarray(matrix)
    if array.ndim != 2:
        raise ValueError(f"matrix must be two-dimensional, got {array.ndim} axes.")
    _validate_stops(tolerance, max_rank)

    dtype = array.dtype if np.issubdtype(array.dtype, np.inexact) else np.float64
    work = array.astype(dtype, copy=True)
    rows = np.arange(work.shape[0])
    cols = np.arange(work.shape[1])

    max_steps = min(work.shape)
    if max_rank is not None:
        max_steps = min(max_steps, max_rank)

    tolerance = max(
        tolerance, min(work.shape) * np.finfo(dtype).eps * np.abs(work).max(initial=0.0)
    )
    rank = _eliminate(work, rows, cols, max_steps, tolerance)

    schur = np.abs(work[rank:, rank:])
    pivot_error = float(schur.max()) if schur.size else 0.0
    lower, diagonal, upper = _assemble_factors(work, rows, cols, rank)

    return PrrLuResult(
        lower=lower,
        diagonal=diagonal,
        upper=upper,
        row_pivots=rows[:rank].copy(),
        col_pivots=cols[:rank].copy(),
        pivot_error=pivot_error,
    )


class _SampledSchur:
    """Schur complement of a lazily sampled matrix on its sampled rows and columns.

    Holds the factors of the pivots taken so far and every sampled row and
    column of the Schur complement they leave. Entries in pivot rows and
    columns are held at exactly zero.
    """

    def __init__(self, sample: MatrixSampler, shape: Tuple[int, int]):
        self._sample = sample
        self.shape = shape
        self.dtype = np.dtype(np.float64)
        #: Largest modulus of the matrix among the entries sampled.
        self.largest = 0.0
        self.rows: Dict[int, np.ndarray] = {}
        self.columns: Dict[int, np.ndarray] = {}
        self.lower = np.zeros((shape[0], 0))
        self.diagonal = np.zeros(0)
        self.upper = np.zeros((0, shape[1]))
        self.row_pivots: List[int] = []
        self.col_pivots: List[int] = []

    def _block(self, rows: Sequence[int], columns: Sequence[int]) -> np.ndarray:
        """The matrix at ``rows`` and ``columns``, in the dtype of every sample."""
        block = np.asarray(self._sample(rows, columns))
        self.largest = max(self.largest, float(np.abs(block).max(initial=0.0)))
        dtype = np.result_type(block.dtype, self.dtype)
        if dtype != self.dtype:
            # a complex block after real ones: every array held is promoted
            self.dtype = dtype
            self.rows = {row: values.astype(dtype) for row, values in self.rows.items()}
            self.columns = {
                column: values.astype(dtype) for column, values in self.columns.items()
            }
            self.lower = self.lower.astype(dtype)
            self.diagonal = self.diagonal.astype(dtype)
            self.upper = self.upper.astype(dtype)
        return block.astype(dtype)

    def add_rows(self, rows: Sequence[int]) -> None:
        """Sample the rows not held yet and hold their Schur complement."""
        new = [row for row in dict.fromkeys(rows) if row not in self.rows]
        if not new:
            return
        block = self._block(new, range(self.shape[1]))
        block -= (self.lower[new] * self.diagonal) @ self.upper
        block[:, self.col_pivots] = 0.0
        self.rows.update(zip(new, block))

    def add_columns(self, columns: Sequence[int]) -> None:
        """Sample the columns not held yet and hold their Schur complement."""
        new = [
            column for column in dict.fromkeys(columns) if column not in self.columns
        ]
        if not new:
            return
        block = self._block(range(self.shape[0]), new)
        block -= self.lower @ (self.diagonal[:, np.newaxis] * self.upper[:, new])
        block[self.row_pivots, :] = 0.0
        self.columns.update(zip(new, np.ascontiguousarray(block.T)))

    def _largest_held(self) -> Tuple[int, int, float]:
        """Row, column and modulus of the largest entry held."""
        best = (0, 0, -1.0)
        for row, values in self.rows.items():
            column = int(np.argmax(np.abs(values)))
            if abs(values[column]) > best[2]:
                best = (row, column, abs(values[column]))
        for column, values in self.columns.items():
            row = int(np.argmax(np.abs(values)))
            if abs(values[row]) > best[2]:
                best = (row, column, abs(values[row]))
        return best

    def rook_pivot(self, rng: np.random.Generator) -> Tuple[int, int, float]:
        """Row, column and modulus of a rook pivot of the Schur complement.

        The search samples a random column not held yet. It starts at the
        largest entry held and moves to the largest of its column, then of
        that row, for as long as the modulus grows. Each move samples the row or column
        it reads, so the pivot is the largest entry of every row and column
        held.
        """
        # the Schur complement vanishes on the rows and columns of the pivots
        # taken, so a search over held entries alone stops at zero once the
        # held rows and columns are those of the pivots
        unheld = np.setdiff1d(np.arange(self.shape[1]), list(self.columns))
        if unheld.size:
            self.add_columns([int(rng.choice(unheld))])
        row, column, modulus = self._largest_held()
        while True:
            self.add_columns([column])
            values = np.abs(self.columns[column])
            best = int(np.argmax(values))
            if values[best] > modulus:
                row, modulus = best, float(values[best])
            self.add_rows([row])
            values = np.abs(self.rows[row])
            best = int(np.argmax(values))
            if values[best] <= modulus:
                return row, column, modulus
            column, modulus = best, float(values[best])

    def eliminate(self, row: int, column: int) -> None:
        """Take the pivot at ``row`` and ``column``, held in both."""
        row_values = self.rows[row].copy()
        pivot = row_values[column]
        # the row and the column hold the pivot to rounding apart. One value
        # for both gives a unit lower and upper factor at the pivot
        self.columns[column][row] = pivot
        column_values = self.columns[column].copy()
        lower, upper = column_values / pivot, row_values / pivot
        for held, values in self.rows.items():
            values -= lower[held] * row_values
            values[column] = 0.0
        for held, values in self.columns.items():
            values -= column_values * upper[held]
            values[row] = 0.0
        self.lower = np.column_stack([self.lower, lower])
        self.diagonal = np.append(self.diagonal, pivot)
        self.upper = np.vstack([self.upper, upper])
        self.row_pivots.append(row)
        self.col_pivots.append(column)


def _validate_starts(
    shape: Tuple[int, int], start_rows: Sequence[int], start_columns: Sequence[int]
) -> None:
    """Reject a shape entry below 1 and start rows or columns outside ``shape``."""
    if min(shape) < 1:
        raise ValueError(f"shape must have entries of at least 1; got {shape}.")
    for name, indices, size in (
        ("start_rows", start_rows, shape[0]),
        ("start_columns", start_columns, shape[1]),
    ):
        outside = [index for index in indices if not 0 <= index < size]
        if outside:
            raise ValueError(f"{name} holds {outside}, outside 0..{size - 1}.")


def rook_prrlu(
    sample: MatrixSampler,
    shape: Tuple[int, int],
    tolerance: float = 0.0,
    max_rank: Optional[int] = None,
    start_rows: Sequence[int] = (),
    start_columns: Sequence[int] = (),
    rng: Optional[np.random.Generator] = None,
) -> PrrLuResult:
    """Factorize a lazily sampled matrix by Gaussian elimination with rook pivoting.

    The matrix is read through ``sample`` in whole rows and whole columns. The
    rows at ``start_rows`` and the columns at ``start_columns`` are read first.
    Each pivot search reads a column drawn at random from those not read yet
    and starts at the largest modulus of the Schur complement on the rows and
    columns read so far. It then reads the column of that entry and moves to
    its largest modulus. It reads that row and moves to its largest modulus
    in turn, until an entry is the largest of both its row and its column.
    Elimination stops once that modulus falls to ``tolerance``, or once
    ``max_rank`` pivots have been taken.

    A tolerance below the rounding level of the entries read,
    ``min(shape) * eps * max|entries|`` with ``eps`` the machine epsilon of
    their dtype, is raised to that level.

    The pivot error covers only the rows and columns read: entries of the
    Schur complement outside them can be larger.

    Args:
        sample: Entries of the matrix, called with row indices and column
            indices and returning the block at them. Every call asks for
            all rows or all columns.
        shape: Number of rows and of columns of the matrix.
        tolerance: Absolute threshold on the modulus of a rook pivot, not
            normalized by the entries of the matrix.
        max_rank: Upper bound on the number of pivots.
        start_rows: Rows read before the first pivot search.
        start_columns: Columns read before the first pivot search.
        rng: Generator of the random columns. ``None`` creates one with
            :func:`numpy.random.default_rng`.

    Raises:
        ValueError: If shape has an entry below 1, a start row or column lies
            outside shape, tolerance is negative or NaN, or max_rank is not a
            positive integer.

    Returns:
        PrrLuResult: The factors, the pivot indices and the pivot error. The
        factors hold the matrix on every pivot row and column.

    Reference:
        Y. Núñez Fernández et al., Learning tensor networks with tensor cross
        interpolation: new algorithms and libraries, SciPost Phys. 18, 104
        (2025), Sec. 3.3.
    """
    _validate_stops(tolerance, max_rank)
    _validate_starts(shape, start_rows, start_columns)

    max_steps = min(shape) if max_rank is None else min(*shape, max_rank)
    schur = _SampledSchur(sample, shape)
    rng = np.random.default_rng() if rng is None else rng
    schur.add_rows(start_rows)
    schur.add_columns(start_columns)
    pivot_error = 0.0
    while len(schur.row_pivots) < min(shape):
        row, column, modulus = schur.rook_pivot(rng)
        rounding = min(shape) * np.finfo(schur.dtype).eps * schur.largest
        if len(schur.row_pivots) == max_steps or modulus <= max(tolerance, rounding):
            pivot_error = modulus
            break
        schur.eliminate(row, column)

    return PrrLuResult(
        lower=schur.lower,
        diagonal=schur.diagonal,
        upper=schur.upper,
        row_pivots=np.array(schur.row_pivots, dtype=int),
        col_pivots=np.array(schur.col_pivots, dtype=int),
        pivot_error=pivot_error,
    )
