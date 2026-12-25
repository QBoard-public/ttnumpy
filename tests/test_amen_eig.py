# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the block eigensolver and its one-site local eigenproblem."""

import unittest
import warnings
from unittest import mock

import numpy as np
import numpy.testing as npt
import scipy.linalg as lin

from ttnumpy import tensor_train
from ttnumpy.logger_config import PACKAGE_LOGGER_NAME
from ttnumpy.solvers import one_site
from ttnumpy.solvers.amen_eig import (
    EigenInfo,
    _append_directions,
    _record_eigenvalues,
    _ResidualTrain,
    _reverse_sites,
    _root_mean_square,
    amen_eig,
)
from ttnumpy.solvers.common import (
    StopReason,
    _SweepStats,
    prepare_left_environment,
    prepare_right_environment,
)
from solver_test_utils import qtt_laplacian_1d


def _random(rng: np.random.Generator, shape: tuple, is_complex: bool) -> np.ndarray:
    """Standard normal array, with an imaginary part when ``is_complex``."""
    values = rng.standard_normal(shape)
    return values + 1j * rng.standard_normal(shape) if is_complex else values


def _chain(site_terms: list, couplings: list) -> tensor_train.TensorTrain:
    """Sum of ``site_terms[k]`` at site k and ``couplings[k]`` between k and k + 1.

    A coupling is a pair of matrices, one for each of the two sites.
    """
    n_sites = len(site_terms)
    dtype = np.result_type(*site_terms, *(m for pair in couplings for m in pair))
    cores = []
    for k, term in enumerate(site_terms):
        core = np.zeros((3, *term.shape, 3), dtype=dtype)
        core[0, :, :, 0] = core[2, :, :, 2] = np.eye(len(term))
        core[0, :, :, 2] = term
        if k < n_sites - 1:
            core[0, :, :, 1] = couplings[k][0]
        if k > 0:
            core[1, :, :, 2] = couplings[k - 1][1]
        cores.append(core)
    return tensor_train.TensorTrain(
        [cores[0][:1], *cores[1:-1], cores[-1][:, :, :, 2:]]
    )


def _random_chain(modes: list, seed: int, is_complex: bool = False):
    """Hermitian operator with random terms on sites and between neighbours.

    The matrices are independent. Terms that commute would have product states
    as eigenvectors, at which a sweep stays whatever their eigenvalue.
    """
    rng = np.random.default_rng(seed)

    def hermitian(mode):
        matrix = _random(rng, (mode, mode), is_complex)
        return matrix + matrix.conj().T

    return _chain(
        [hermitian(mode) for mode in modes],
        [(hermitian(m), hermitian(n)) for m, n in zip(modes[:-1], modes[1:])],
    )


def _general_chain(modes: list, seed: int, is_complex: bool = False):
    """Random chain whose Hermitian and skew-Hermitian parts are of one size."""
    hermitian = _random_chain(modes, seed, is_complex)
    rng = np.random.default_rng(seed + 100)
    terms = [_random(rng, (mode, mode), is_complex) for mode in modes]
    zeros = [np.zeros((mode, mode)) for mode in modes]
    return hermitian + _chain(
        [term - term.conj().T for term in terms], list(zip(zeros, zeros[1:]))
    )


def _convection_diffusion(order: int, velocity: float) -> tuple:
    """``-u'' + velocity u'`` by central differences on 2^order inner points.

    Returns:
        The operator and its four lowest eigenvalues, in closed form.
    """
    step = 1 / (2**order + 1)
    # ones above the diagonal: the binary number of the row is one lower than
    # that of the column, with a carry from the last site to the first
    raised, carried = np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0, 0], [1, 0]])
    core = np.zeros((2, 2, 2, 2))
    core[0, :, :, 0], core[0, :, :, 1] = np.eye(2), raised
    core[1, :, :, 1] = carried
    last = np.stack([raised, carried])[..., None]
    upper = tensor_train.TensorTrain([core[:1]] + [core] * (order - 2) + [last])
    lower = upper.transpose()
    laplacian = (tensor_train.eye([2] * order) * 2 - upper - lower) * (1 / step**2)
    gradient = (upper - lower) * (0.5 / step)
    waves = np.cos(np.arange(1, 5) * np.pi * step)
    values = 2 / step**2 * (1 - np.sqrt(1 - (velocity * step / 2) ** 2) * waves)
    return laplacian + gradient * velocity, values


def _critical_ising(n_sites: int) -> tensor_train.TensorTrain:
    """``-sum Z Z - sum X`` on an open chain."""
    z, x = np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [1.0, 0.0]])
    return _chain([-x] * n_sites, [(-z, z)] * (n_sites - 1))


def _laplacian(order: int) -> tensor_train.TensorTrain:
    """1-D Dirichlet Laplacian ``-u''`` on ``2^order`` points in QTT format."""
    return qtt_laplacian_1d(order)[0] * -1.0


def _laplacian_eigenvalues(order: int) -> np.ndarray:
    """Eigenvalues of :func:`_laplacian`, ascending."""
    size = 2**order
    angles = np.arange(1, size + 1) * np.pi / (2 * (size + 1))
    return 4 * (size + 1) ** 2 * np.sin(angles) ** 2


def _neumann_laplacian(order: int) -> tensor_train.TensorTrain:
    """Second differences with zero flux at both ends, lowest eigenvalue 0."""
    corners = [
        tensor_train.TensorTrain([np.diag(entries)[None, :, :, None]] * order)
        for entries in ([1.0, 0.0], [0.0, 1.0])
    ]
    return _laplacian(order) - (corners[0] + corners[1]) * (2**order + 1) ** 2


def _vectors(trains: list) -> np.ndarray:
    """Trains as the columns of a matrix."""
    return np.stack([train.get_full_tensor().ravel() for train in trains], axis=1)


class TestAmenEigHermitian(unittest.TestCase):
    """Eigenpairs, stopping and argument checks with a Hermitian operator."""

    def _check(self, A, values, eigenvectors, expected, atol):
        """Eigenvalues against ``expected``, orthonormality and residuals."""
        npt.assert_allclose(values, expected, rtol=0, atol=atol)
        vectors = _vectors(eigenvectors)
        npt.assert_allclose(
            vectors.conj().T @ vectors, np.eye(len(values)), rtol=0, atol=1e-10
        )
        # the residual is of first order in the truncated part of the vectors,
        # the eigenvalue error of second
        matrix = A.matricize()
        npt.assert_allclose(
            matrix @ vectors,
            vectors * values,
            rtol=0,
            atol=1e-5 * lin.norm(matrix, 2),
        )

    def test_laplacian_1d(self):
        A = _laplacian(8)
        values, vectors = amen_eig(A, 4, seed=0, hermitian=True)
        self._check(A, values, vectors, _laplacian_eigenvalues(8)[:4], 1e-7)

    def test_laplacian_2d_has_both_copies_of_a_degenerate_pair(self):
        """Six states end between two levels of the square."""
        order = 4
        one, laplacian = tensor_train.eye([2] * order), _laplacian(order)
        A = tensor_train.kron(laplacian, one) + tensor_train.kron(one, laplacian)
        single = _laplacian_eigenvalues(order)
        expected = np.sort(np.add.outer(single, single).ravel())[:6]
        self.assertAlmostEqual(expected[1], expected[2])
        values, vectors = amen_eig(A, 6, seed=0, hermitian=True)
        self._check(A, values, vectors, expected, 1e-7)

    def test_critical_ising_chain(self):
        """Closed form: free fermions with energies 4 sin((2j-1) pi / (4d+2))."""
        n_sites = 24
        unit = np.pi / (4 * n_sites + 2)
        ground = 1 - 1 / np.sin(unit)
        first, second = 4 * np.sin(unit), 4 * np.sin(3 * unit)
        expected = ground + np.array([0, first, second, first + second])
        for direct_solve_size in (500, 0):
            with self.subTest(direct_solve_size=direct_solve_size):
                values, _, info = amen_eig(
                    _critical_ising(n_sites),
                    4,
                    residual_tol=1e-5,
                    direct_solve_size=direct_solve_size,
                    seed=0,
                    return_info=True,
                    hermitian=True,
                )
                npt.assert_allclose(values, expected, rtol=0, atol=1e-8)
                self.assertTrue(info.converged)
                self.assertGreater(info.local_solves, 0)
                self.assertEqual(info.local_inexact, 0)

    def test_unequal_modes_real_and_complex(self):
        for is_complex in (False, True):
            for direct_solve_size in (500, 0):
                with self.subTest(
                    is_complex=is_complex, direct_solve_size=direct_solve_size
                ):
                    A = _random_chain([3, 5, 2, 4, 3], 1, is_complex)
                    values, vectors = amen_eig(
                        A,
                        3,
                        direct_solve_size=direct_solve_size,
                        seed=0,
                        hermitian=True,
                    )
                    self.assertTrue(np.isrealobj(values))
                    expected = lin.eigvalsh(A.matricize())[:3]
                    self._check(A, values, vectors, expected, 1e-8)

    def test_highest_eigenpairs(self):
        """The eigenvalue of largest modulus is at the other end."""
        for is_complex in (False, True):
            A = _random_chain([3, 2, 4, 3, 2], 1, is_complex)
            matrix = A.matricize()
            spectrum = lin.eigvalsh(matrix)
            self.assertGreater(-spectrum[0], spectrum[-1])
            for direct_solve_size in (500, 0):
                with self.subTest(complex=is_complex, direct=direct_solve_size):
                    values, vectors, info = amen_eig(
                        A,
                        3,
                        which="highest",
                        direct_solve_size=direct_solve_size,
                        return_info=True,
                        seed=0,
                        hermitian=True,
                    )
                    self._check(A, values, vectors, spectrum[::-1][:3], 1e-7)
                    dense = _vectors(vectors)
                    npt.assert_allclose(
                        np.multiply(info.residuals, info.operator_norm),
                        lin.norm(matrix @ dense - dense * values, axis=0),
                        rtol=0,
                        atol=1e-9,
                    )

    def test_highest_repeats_the_run_for_the_negated_operator(self):
        """The changes between sweeps depend on the start of the iteration."""
        # negation changes the last core, which is in the right environments
        A = _random_chain([3, 2, 4, 3, 2], 1).orthonormalize(canonical="left")
        self.assertEqual(A.orth_center, 4)
        values, _, info = amen_eig(
            A, 3, which="highest", return_info=True, seed=0, hermitian=True
        )
        negated, _, expected = amen_eig(-A, 3, return_info=True, seed=0, hermitian=True)
        npt.assert_array_equal(values, -negated)
        self.assertEqual(info.eigenvalue_changes, expected.eigenvalue_changes)

    def test_two_cores(self):
        A = _random_chain([4, 6], 2)
        values, vectors = amen_eig(A, 5, seed=0, hermitian=True)
        self._check(A, values, vectors, lin.eigvalsh(A.matricize())[:5], 1e-9)

    def test_all_eigenpairs(self):
        A = _random_chain([2, 3, 2], 3)
        values, vectors = amen_eig(A, 12, seed=0, hermitian=True)
        self._check(A, values, vectors, lin.eigvalsh(A.matricize()), 1e-9)

    def test_one_state_within_the_bonds_of_the_start(self):
        """Bond 8 holds every vector on six sites of mode 2."""
        A = _critical_ising(6)
        x0 = tensor_train.rand([2] * 6, ranks=8, seed=0)
        before = [core.copy() for core in x0.cores]
        values, vectors, info = amen_eig(A, 1, x0=x0, return_info=True, hermitian=True)
        self._check(A, values, vectors, lin.eigvalsh(A.matricize())[:1], 1e-10)
        self.assertLessEqual(max(info.max_bonds), 8)
        for core, copy in zip(x0.cores, before):
            npt.assert_array_equal(core, copy)

    def test_one_state_from_a_product_start(self):
        """The bonds start at 1 and only the enrichment raises them."""
        n_sites = 24
        A = _critical_ising(n_sites)
        expected = 1 - 1 / np.sin(np.pi / (4 * n_sites + 2))
        for direct_solve_size in (500, 0):
            with self.subTest(direct_solve_size=direct_solve_size):
                values, vectors, info = amen_eig(
                    A,
                    residual_tol=1e-5,
                    direct_solve_size=direct_solve_size,
                    seed=0,
                    return_info=True,
                    hermitian=True,
                )
                npt.assert_allclose(values, [expected], rtol=0, atol=1e-8)
                self.assertTrue(info.converged)
                self.assertAlmostEqual(vectors[0].tt_norm(), 1.0)
        values, _, info = amen_eig(
            A, kickrank=0, seed=0, return_info=True, hermitian=True
        )
        self.assertEqual(max(info.max_bonds), 1)
        self.assertGreater(values[0], expected + 0.5)

    def test_zero_eigenvalue(self):
        """A change relative to the eigenvalue is not defined here."""
        A = _neumann_laplacian(8)
        self.assertLess(abs(lin.eigvalsh(A.matricize())[0]), 1e-9)
        for hermitian in (True, False):
            with self.subTest(hermitian=hermitian):
                values, vectors, info = amen_eig(
                    A, hermitian=hermitian, seed=0, return_info=True
                )
                self.assertEqual(info.stop_reason, StopReason.STAGNATED)
                self.assertLess(info.num_sweeps_run, 20)
                self.assertLess(abs(values[0]), 1e-9)
                self.assertEqual(info.eigenvalue_changes[-1], 0.0)
                constant = _vectors(vectors)[:, 0] * 16
                npt.assert_allclose(np.abs(constant), 1, rtol=0, atol=1e-4)

    def test_max_rank_bounds_the_enrichment(self):
        A = _critical_ising(10)
        values, vectors, info = amen_eig(
            A, max_rank=3, seed=0, return_info=True, hermitian=True
        )
        self.assertEqual(max(info.max_bonds), 3)
        self.assertEqual(max(vectors[0].bonds), 3)
        error = values[0] - lin.eigvalsh(A.matricize())[0]
        self.assertGreater(error, 0)
        self.assertLess(error, 0.05)

    def test_max_rank_caps_every_bond(self):
        """The values from capped trains are upper bounds of the eigenvalues."""
        A = _critical_ising(8)
        expected = lin.eigvalsh(A.matricize())[:3]
        values, vectors, info = amen_eig(
            A,
            3,
            max_rank=4,
            eigenvalue_tol=1e-15,
            seed=0,
            return_info=True,
            hermitian=True,
        )
        self.assertEqual(max(info.max_bonds), 4)
        self.assertEqual(max(max(vector.bonds) for vector in vectors), 4)
        self.assertTrue(np.all(values > expected))
        self.assertLess(np.abs(values - expected).max(), 0.5)

    def test_error_threshold_sets_the_bonds(self):
        A = _critical_ising(10)
        bonds = [
            amen_eig(
                A, 2, error_threshold=cutoff, seed=0, return_info=True, hermitian=True
            )[2]
            for cutoff in (1e-2, 1e-4, 1e-8)
        ]
        bonds = [info.max_bonds[-1] for info in bonds]
        self.assertLess(bonds[0], bonds[1])
        self.assertLess(bonds[1], bonds[2])

    def test_info(self):
        A = _critical_ising(8)
        values, vectors, info = amen_eig(A, 3, seed=0, return_info=True, hermitian=True)
        self.assertGreaterEqual(info.num_sweeps_run, 2)
        self.assertEqual(len(info.eigenvalue_changes), info.num_sweeps_run - 1)
        self.assertLessEqual(info.eigenvalue_changes[-1], 1e-8)
        self.assertEqual(len(info.max_bonds), info.num_sweeps_run)
        self.assertEqual(info.max_bonds[-1], max(vectors[0].bonds))
        dense = _vectors(vectors)
        matrix = A.matricize()
        operator_norm = np.sqrt(np.mean(lin.svdvals(matrix) ** 2))
        self.assertAlmostEqual(info.operator_norm, operator_norm, places=10)
        self.assertLessEqual(operator_norm, lin.norm(matrix, 2))
        expected = lin.norm(matrix @ dense - dense * values, axis=0) / operator_norm
        npt.assert_allclose(info.residuals, expected, rtol=1e-6, atol=1e-13)

    def test_stop_reason_of_settled_eigenvalues(self):
        """Only a residual within ``residual_tol`` counts as converged."""
        A = _critical_ising(8)
        for hermitian in (True, False):
            options = {"hermitian": hermitian, "seed": 0, "return_info": True}
            expected, _, info = amen_eig(A, 3, **options)
            self.assertEqual(info.stop_reason, StopReason.STAGNATED)
            self.assertFalse(info.converged)
            largest = max(info.residuals)
            self.assertGreater(largest, min(info.residuals))
            for factor, reason in (
                (1.01, StopReason.CONVERGED),
                (0.99, StopReason.STAGNATED),
            ):
                with self.subTest(hermitian=hermitian, factor=factor):
                    warns = reason is StopReason.STAGNATED
                    context = self.assertLogs if warns else self.assertNoLogs
                    with context(PACKAGE_LOGGER_NAME, level="WARNING") as logs:
                        values, _, info = amen_eig(
                            A, 3, residual_tol=factor * largest, **options
                        )
                    self.assertEqual(info.stop_reason, reason)
                    self.assertEqual(info.converged, not warns)
                    npt.assert_array_equal(values, expected)
                    if warns:
                        self.assertEqual(len(logs.output), 1)
                        self.assertIn("residual_tol", logs.output[0])

    def test_missed_residual_warns_without_info(self):
        with self.assertLogs(PACKAGE_LOGGER_NAME, level="WARNING") as logs:
            result = amen_eig(
                _critical_ising(8),
                3,
                hermitian=True,
                max_rank=3,
                residual_tol=1e-6,
                seed=0,
            )
        self.assertEqual(len(result), 2)
        self.assertIn("residual_tol", logs.output[0])

    def test_no_convergence_before_the_eigenvalues_settle(self):
        """The residual is within the tolerance after the only sweep."""
        with self.assertLogs(PACKAGE_LOGGER_NAME, level="WARNING") as logs:
            _, _, info = amen_eig(
                _critical_ising(6),
                2,
                max_sweeps=1,
                residual_tol=1.0,
                seed=0,
                return_info=True,
            )
        self.assertLess(max(info.residuals), 1.0)
        self.assertEqual(info.stop_reason, StopReason.MAX_SWEEPS)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("eigenvalue_tol", logs.output[0])

    def test_operator_norm_of_a_long_train(self):
        """``||A||_F`` is 2^600 here and its square exceeds the double range."""
        self.assertAlmostEqual(
            _root_mean_square(tensor_train.eye([2] * 1200) * 3.0), 3.0
        )

    def test_stops_at_max_sweeps(self):
        """One sweep has no change to test."""
        with self.assertLogs(PACKAGE_LOGGER_NAME, level="WARNING"):
            _, _, info = amen_eig(
                _critical_ising(6),
                2,
                max_sweeps=1,
                seed=0,
                return_info=True,
                hermitian=True,
            )
        self.assertEqual(info.stop_reason, StopReason.MAX_SWEEPS)
        self.assertEqual(info.num_sweeps_run, 1)
        self.assertEqual(info.eigenvalue_changes, [])

    def test_stopping_rule(self):
        """The tolerance is relative, here to an eigenvalue of modulus 100."""
        previous = np.array([-100.0, 1.0])
        for change, expected in (
            ([-1.0, 0.5], False),
            ([-1.0, 1.0], True),
            ([-1e-7, 0.0], True),
        ):
            with self.subTest(change=change):
                info = EigenInfo()
                settled = _record_eigenvalues(
                    info, previous + change, previous, 1e-8, True, True, 0.0
                )
                self.assertIs(settled, expected)
                self.assertAlmostEqual(
                    info.eigenvalue_changes[0], max(np.abs(change)) / 100, delta=1e-3
                )

    def test_local_solves_are_counted_once(self):
        lobpcg = one_site.spla.lobpcg
        with mock.patch.object(one_site.spla, "lobpcg", side_effect=lobpcg) as calls:
            info = amen_eig(
                _critical_ising(6),
                2,
                direct_solve_size=8,
                seed=0,
                return_info=True,
                hermitian=True,
            )[2]
        self.assertGreater(info.num_sweeps_run, 1)
        self.assertEqual(info.local_solves, calls.call_count)

    def test_stagnates_at_rounding(self):
        """On 2^18 points the eigenvalues are resolved to 1e-6, not 1e-14."""
        with self.assertNoLogs(PACKAGE_LOGGER_NAME, level="WARNING"):
            values, _, info = amen_eig(
                self._fine_laplacian(18),
                3,
                eigenvalue_tol=1e-14,
                seed=0,
                return_info=True,
                hermitian=True,
            )
        self.assertEqual(info.stop_reason, StopReason.STAGNATED)
        self.assertLess(info.num_sweeps_run, 20)
        npt.assert_allclose(values, (np.arange(1, 4) * np.pi) ** 2, rtol=1e-4)

    @staticmethod
    def _fine_laplacian(order):
        """The Laplacian of :func:`_laplacian` from its exact bond-3 cores."""
        one, shift = np.eye(2), np.array([[0.0, 1.0], [0.0, 0.0]])
        core = np.zeros((3, 2, 2, 3))
        core[0, :, :, 0] = one
        core[0, :, :, 1], core[1, :, :, 1] = shift.T, shift
        core[0, :, :, 2], core[2, :, :, 2] = shift, shift.T
        last = np.stack([2 * one - shift - shift.T, -shift, -shift.T])
        A = tensor_train.TensorTrain([core[:1], *[core] * (order - 2), last[..., None]])
        return A * (2.0**order + 1) ** 2

    def test_seed_fixes_the_result(self):
        """The global NumPy generator is neither used nor changed."""
        A = _critical_ising(8)
        state = np.random.get_state()[1].copy()
        first, second = amen_eig(A, 3, seed=5, hermitian=True), amen_eig(
            A, 3, seed=5, hermitian=True
        )
        npt.assert_array_equal(first[0], second[0])
        npt.assert_array_equal(_vectors(first[1]), _vectors(second[1]))
        npt.assert_array_equal(np.random.get_state()[1], state)

    def test_eigenvectors_do_not_share_memory(self):
        _, vectors = amen_eig(_critical_ising(5), 2, seed=0, hermitian=True)
        for first, second in zip(vectors[0].cores, vectors[1].cores):
            self.assertFalse(np.shares_memory(first, second))
        self.assertEqual(vectors[0].orth_center, 0)
        self.assertAlmostEqual(vectors[0].tt_norm(), 1.0)

    def test_invalid_arguments(self):
        A = _critical_ising(4)
        for name, value in (
            ("num_eigenpairs", 0),
            ("num_eigenpairs", 17),
            ("which", "largest"),
            ("kickrank", -1),
            ("max_sweeps", 0),
            ("eigenvalue_tol", 0.0),
            ("residual_tol", 0.0),
            ("max_rank", 0),
        ):
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, name):
                    amen_eig(A, **{name: value}, hermitian=True)
        with self.assertRaisesRegex(ValueError, "max_rank=2"):
            amen_eig(A, 5, max_rank=2, hermitian=True)
        with self.assertRaisesRegex(ValueError, "first core of x0"):
            amen_eig(A, 3, x0=tensor_train.ones([2] * 4), hermitian=True)

    def test_invalid_operator_or_start(self):
        A = _critical_ising(4)
        vector = tensor_train.ones([2] * 4)
        with self.assertRaises(tensor_train.WrongTTType):
            amen_eig(vector, hermitian=True)
        with self.assertRaises(tensor_train.WrongTTType):
            amen_eig(A, x0=A, hermitian=True)
        with self.assertRaises(tensor_train.DimensionMismatch):
            amen_eig(A, x0=tensor_train.ones([2, 2, 3, 2]), hermitian=True)
        with self.assertRaises(tensor_train.DimensionMismatch):
            amen_eig(tensor_train.rand([(2, 3)] * 4, seed=0), hermitian=True)

    def test_rejects_a_non_hermitian_operator(self):
        """A complex symmetric operator is not Hermitian either."""
        upwind = np.eye(3) - np.eye(3, k=-1)
        symmetric = np.array([[1.0, 1j, 0], [1j, 2.0, 0], [0, 0, 3.0]])
        for term in (upwind, symmetric):
            A = _chain([term] * 3, [(np.eye(3), np.eye(3))] * 2)
            with self.subTest(term=term), self.assertRaisesRegex(ValueError, "Herm"):
                amen_eig(A, hermitian=True)
            hermitian = (A + A.transpose(conjugate=True)) * 0.5
            values, _ = amen_eig(hermitian, 2, seed=0, hermitian=True)
            expected = lin.eigvalsh(hermitian.matricize())[:2]
            npt.assert_allclose(values, expected, rtol=0, atol=1e-9)


class TestAmenEigGeneral(unittest.TestCase):
    """Eigenpairs of operators that are not Hermitian."""

    def _check(self, A, values, eigenvectors, expected, atol):
        """Eigenvalues in the order of ``expected``, unit norms and residuals."""
        npt.assert_allclose(values.real, expected.real, rtol=0, atol=atol)
        distances = np.abs(values[:, None] - expected)
        npt.assert_allclose(distances.min(axis=0), 0, atol=atol)
        npt.assert_allclose(distances.min(axis=1), 0, atol=atol)
        vectors = _vectors(eigenvectors)
        npt.assert_allclose(lin.norm(vectors, axis=0), 1, rtol=1e-10)
        matrix = A.matricize()
        npt.assert_allclose(
            matrix @ vectors, vectors * values, atol=1e-5 * lin.norm(matrix, 2)
        )

    def test_both_ends_real_and_complex(self):
        for is_complex in (False, True):
            A = _general_chain([3, 2, 4, 3, 2], 1, is_complex)
            spectrum = np.sort_complex(lin.eigvals(A.matricize()))
            self.assertGreater(np.abs(spectrum[:4].imag).max(), 1)
            for which, expected in (
                ("lowest", spectrum[:4]),
                ("highest", spectrum[::-1][:4]),
            ):
                for direct_solve_size in (500, 0):
                    with self.subTest(
                        is_complex=is_complex, which=which, direct=direct_solve_size
                    ):
                        values, vectors, info = amen_eig(
                            A,
                            4,
                            which,
                            residual_tol=1e-5,
                            direct_solve_size=direct_solve_size,
                            return_info=True,
                            seed=0,
                        )
                        self._check(A, values, vectors, expected, 1e-6)
                        self.assertTrue(info.converged)
                        self.assertEqual(info.local_inexact, 0)
                        self.assertEqual(info.local_solves > 0, direct_solve_size == 0)
                        npt.assert_allclose(
                            np.multiply(info.residuals, info.operator_norm),
                            [
                                (A.dot(x) - x * complex(w)).tt_norm()
                                for w, x in zip(values, vectors)
                            ],
                            rtol=0,
                            atol=1e-9,
                        )

    def test_one_value_of_a_conjugate_pair(self):
        A = _general_chain([3, 2, 4, 3, 2], 1)
        spectrum = np.sort_complex(lin.eigvals(A.matricize()))
        cut = next(k for k in range(2, 9) if spectrum[k - 1].imag < 0)
        values, vectors = amen_eig(A, cut, seed=0)
        self.assertEqual((len(values), len(vectors)), (cut, cut))
        npt.assert_allclose(values.real, spectrum[:cut].real, atol=1e-7)
        self.assertAlmostEqual(abs(values[-1].imag), abs(spectrum[cut - 1].imag))
        # a real operator keeps the shared cores real
        self.assertTrue(np.isrealobj(vectors[0].cores[1]))

    def test_convection_diffusion(self):
        """The eigenvectors are far from orthogonal, by a factor exp(15)."""
        A, expected = _convection_diffusion(9, 30.0)
        values, _ = amen_eig(A, 4, seed=0)
        npt.assert_allclose(values, expected, rtol=1e-6)

    def test_one_state_from_a_product_start(self):
        """On the fine grid 1e-6 times the operator exceeds the eigenvalue."""
        A, expected = _convection_diffusion(12, 10.0)
        values, _, info = amen_eig(A, residual_tol=1e-5, seed=0, return_info=True)
        npt.assert_allclose(values, expected[:1], rtol=1e-7)
        self.assertTrue(info.converged)

        A = _general_chain([3, 2, 4, 3, 2], 1, True)
        spectrum = np.sort_complex(lin.eigvals(A.matricize()))
        for direct_solve_size in (500, 0):
            with self.subTest(direct_solve_size=direct_solve_size):
                values, vectors = amen_eig(
                    A, direct_solve_size=direct_solve_size, seed=0
                )
                self._check(A, values, vectors, spectrum[:1], 1e-8)

    def test_all_eigenpairs(self):
        A = _general_chain([2, 3, 2], 2)
        values, vectors = amen_eig(A, 12, seed=0)
        self._check(
            A, values, vectors, np.sort_complex(lin.eigvals(A.matricize())), 1e-8
        )

    def test_agrees_with_the_hermitian_solver(self):
        A = _random_chain([2, 3, 2, 3, 2], 3)
        expected, _ = amen_eig(A, 3, hermitian=True, seed=0)
        values, _ = amen_eig(A, 3, seed=0)
        self.assertTrue(np.iscomplexobj(values))
        npt.assert_allclose(values, expected, rtol=0, atol=1e-9)

    def test_stopping_rule(self):
        """Values of equal real part can change places between sweeps."""
        previous = np.array([1 + 2j, 1 - 2j, 1 + 5j])
        for values, all_solved, expected in (
            (previous[[1, 2, 0]], True, True),
            (previous[[1, 2, 0]], False, False),
            (previous + 1, True, False),
            (previous[[0, 0, 2]], True, False),
        ):
            with self.subTest(values=values, all_solved=all_solved):
                settled = _record_eigenvalues(
                    EigenInfo(), values, previous, 1e-8, False, all_solved, 0.0
                )
                self.assertIs(settled, expected)

    def test_values_below_rounding_count_as_unchanged(self):
        """Holds when every value of both sweeps is below it."""
        for hermitian in (True, False):
            for value, previous, change in (
                (2e-15, -1e-15, 0.0),
                (2e-15, 1.0, 5e14),
                (1.0, 2e-15, 1.0),
            ):
                with self.subTest(hermitian=hermitian, value=value, previous=previous):
                    info = EigenInfo()
                    settled = _record_eigenvalues(
                        info,
                        np.array([value]),
                        np.array([previous]),
                        1e-8,
                        hermitian,
                        True,
                        1e-14,
                    )
                    risen = hermitian and value > max(previous, 1e-14)
                    self.assertIs(settled, change == 0.0 or risen)
                    npt.assert_allclose(info.eigenvalue_changes, [change], rtol=1e-6)

    def test_eigenvalues_do_not_settle_after_failed_local_solves(self):
        A = _general_chain([3, 2, 4, 3, 2], 1)
        failure = one_site.spla.ArpackNoConvergence("", np.empty(0), np.empty((0, 0)))
        with (
            mock.patch.object(one_site.spla, "eigs", side_effect=failure),
            self.assertLogs(PACKAGE_LOGGER_NAME, level="WARNING"),
        ):
            _, _, info = amen_eig(
                A, 2, direct_solve_size=0, max_sweeps=3, return_info=True, seed=0
            )
        self.assertEqual(info.stop_reason, StopReason.MAX_SWEEPS)
        self.assertGreater(info.local_inexact, 0)
        self.assertEqual(info.local_inexact, info.local_solves)


class TestEnrichment(unittest.TestCase):
    """The residual train and the directions added to a core."""

    modes = [6, 2, 2]

    def _states(self, is_complex):
        """Operator, right-orthogonal train and an orthonormal centre."""
        A = _general_chain(self.modes, 3, is_complex)
        rng = np.random.default_rng(4)
        x = tensor_train.rand(self.modes, ranks=2, seed=rng)
        x = x.orthonormalize(canonical="right")
        centre, _ = lin.qr(_random(rng, (12, 3), is_complex), mode="economic")
        return A, x, centre.reshape(1, 6, 2, 3)

    @staticmethod
    def _residual(A, x, centre, site):
        """Dense ``A X - X (X^H A X)`` indexed (6, 2, 2, state)."""
        states = []
        for state in range(centre.shape[3]):
            cores = [*x.cores]
            cores[site] = centre[:, :, None, :, state]
            states.append(tensor_train.TensorTrain(cores))
        states, matrix = _vectors(states), A.matricize()
        residual = matrix @ states - states @ (states.conj().T @ matrix @ states)
        return residual.reshape(6, 2, 2, -1)

    def test_residuals_are_those_of_the_dense_states(self):
        """The right frames of z span the whole space at bonds 4 and 2."""
        for is_complex in (False, True):
            with self.subTest(is_complex=is_complex):
                A, x, centre = self._states(is_complex)
                residual_train = _ResidualTrain(A, x, 4, np.random.default_rng(5))
                self.assertEqual(residual_train.z.bonds, [1, 4, 2, 1])
                left_env, right_env = [None] * 3, [None] * 3
                for k in range(2, -1, -1):
                    prepare_right_environment(k, right_env, x, x, A)
                dense = self._residual(A, x, centre, 0)
                x_frame = z_frame = np.eye(6)
                for k in range(2):
                    prepare_left_environment(k, left_env, x, x, A)
                    residual_train.prepare_left(k, A, x)
                    enrichment = residual_train.update(
                        k, A.cores[k], centre, left_env[k], right_env[k]
                    )
                    rows = [6, x_frame.shape[1] * 2][k]
                    expected = np.tensordot(x_frame.conj(), dense, axes=(0, 0))
                    expected = expected.reshape(rows, -1)
                    npt.assert_allclose(
                        enrichment @ enrichment.conj().T,
                        expected @ expected.conj().T,
                        atol=1e-9,
                    )
                    rows = [6, z_frame.shape[1] * 2][k]
                    expected = np.tensordot(z_frame.conj(), dense, axes=(0, 0))
                    leading = lin.svd(expected.reshape(rows, -1))[0][:, :4]
                    core = residual_train.z.cores[k].reshape(rows, -1)
                    npt.assert_allclose(
                        core @ core.conj().T, leading @ leading.conj().T, atol=1e-9
                    )
                    if k == 1:
                        break
                    # the same states with the centre at the next site
                    U, carry = lin.qr(centre.reshape(6, -1), mode="economic")
                    x.cores[0] = U.reshape(1, 6, 1, -1)
                    x_frame, z_frame = U, core
                    centre = np.einsum(
                        "ars,rnc->ancs",
                        carry.reshape(-1, 2, 3),
                        x.cores[1][:, :, 0, :],
                    )

    def test_reversed_environments(self):
        """They equal those built from the reversed trains."""
        for is_complex in (False, True):
            with self.subTest(is_complex=is_complex):
                A, x, _ = self._states(is_complex)
                residual_train = _ResidualTrain(A, x, 2, np.random.default_rng(5))
                for k in range(3):
                    residual_train.prepare_left(k, A, x)
                residual_train.reverse()
                z, x, A = residual_train.z, _reverse_sites(x), _reverse_sites(A)
                image, overlap = [None] * 3, [None] * 3
                for k in range(2, -1, -1):
                    prepare_right_environment(k, image, z, x, A)
                    prepare_right_environment(k, overlap, z, x)
                    npt.assert_allclose(residual_train.right_image[k], image[k])
                    npt.assert_allclose(residual_train.right_overlap[k], overlap[k])

    def test_added_directions(self):
        """They are the leading ones orthogonal to the core."""
        rng = np.random.default_rng(6)
        for is_complex in (False, True):
            U, _ = lin.qr(_random(rng, (10, 3), is_complex), mode="economic")
            residual = _random(rng, (10, 4), is_complex) * [1, 10, 100, 1000]
            residual = residual + 1e5 * U[:, :1]
            for count in (0, 2, 7):
                with self.subTest(is_complex=is_complex, count=count):
                    Q, coefficients = _append_directions(U, residual, count)
                    n_columns = 3 + min(count, 4)
                    self.assertEqual(Q.shape, (10, n_columns))
                    npt.assert_allclose(
                        Q.conj().T @ Q, np.eye(n_columns), rtol=0, atol=1e-12
                    )
                    npt.assert_allclose(Q @ coefficients, U, rtol=0, atol=1e-12)
                    rest = residual - U @ (U.conj().T @ residual)
                    remainder = lin.norm(rest - Q @ (Q.conj().T @ rest), 2)
                    dropped = [*lin.svdvals(rest), 0.0][min(count, 4)]
                    npt.assert_allclose(remainder, dropped, rtol=1e-8, atol=1e-8)

    def test_every_svd_uses_gesvd(self):
        """The default driver, gesdd, does not converge on some residuals."""
        with mock.patch.object(lin, "svd", side_effect=lin.svd) as calls:
            amen_eig(_critical_ising(5), 2, max_sweeps=1, hermitian=True, seed=0)
        drivers = {call.kwargs.get("lapack_driver") for call in calls.call_args_list}
        self.assertEqual(drivers, {"gesvd"})

    def test_added_directions_of_a_residual_within_the_core(self):
        U, _ = lin.qr(np.random.default_rng(7).standard_normal((9, 4)), mode="economic")
        Q, coefficients = _append_directions(U, U * 3.0, 4)
        npt.assert_allclose(Q.T @ Q, np.eye(8), rtol=0, atol=1e-12)
        npt.assert_allclose(Q @ coefficients, U, rtol=0, atol=1e-12)


class TestLocalEigenproblem(unittest.TestCase):
    """The one-site eigenproblem at the middle site of three."""

    modes, bonds, site = [5, 6, 5], [1, 4, 5, 1], 1

    def setUp(self):
        self.problems = {c: self._problem(c) for c in (False, True)}

    def _problem(self, is_complex):
        """Operator, environments and explicit local matrix for a random frame."""
        A = _random_chain(self.modes, 6, is_complex)
        rng = np.random.default_rng(7)
        x = tensor_train.TensorTrain(
            [
                _random(rng, (self.bonds[k], mode, 1, self.bonds[k + 1]), is_complex)
                for k, mode in enumerate(self.modes)
            ]
        ).orthonormalize(canonical="mix", center_position=self.site)
        left_env, right_env = [None] * 3, [None] * 3
        for k in range(self.site + 1):
            prepare_left_environment(k, left_env, x, x, A)
        for k in range(2, self.site - 1, -1):
            prepare_right_environment(k, right_env, x, x, A)
        matrix = one_site.local_explicit_matrix_one_site(
            self.site, left_env, right_env, A
        )
        return A, left_env, right_env, matrix

    def _mode_blocks(self, matrix):
        """``matrix`` with the entries between different bond indices removed."""
        shape = (4, 6, 5)
        full = matrix.reshape(shape * 2)
        blocks = np.zeros_like(full)
        for i in range(4):
            for k in range(5):
                blocks[i, :, k, i, :, k] = full[i, :, k, i, :, k]
        return blocks.reshape(matrix.shape)

    def _preconditioner(self, problem, shift):
        """Dense matrix of the preconditioner at ``shift``."""
        A, left_env, right_env, matrix = problem
        blocks = one_site._diagonalize_mode_blocks(
            left_env[self.site], A.cores[self.site], right_env[self.site]
        )
        operator = one_site._mode_block_preconditioner(*blocks, shift)
        return operator.matmat(np.eye(len(matrix)))

    def test_local_matrix_is_hermitian(self):
        for is_complex, (_, _, _, matrix) in self.problems.items():
            with self.subTest(is_complex=is_complex):
                npt.assert_allclose(matrix, matrix.conj().T, rtol=0, atol=1e-12)

    # a random start needs more iterations than one from the previous site
    @mock.patch.object(one_site, "_LOBPCG_MAX_ITERATIONS", 300)
    def test_direct_and_iterative_solves_agree(self):
        for is_complex, (A, left_env, right_env, matrix) in self.problems.items():
            expected = lin.eigvalsh(matrix)[:3]
            start = np.random.default_rng(8).standard_normal((4, 6, 5, 3))
            for direct_solve_size, n_iterative in ((120, 0), (119, 1)):
                with self.subTest(is_complex=is_complex, n_iterative=n_iterative):
                    stats = _SweepStats()
                    values, vectors = one_site._solve_local_eigen_one_site(
                        1, A, left_env, right_env, start, direct_solve_size, stats
                    )
                    self.assertEqual(stats.local_solves, n_iterative)
                    self.assertEqual(stats.local_inexact, 0)
                    npt.assert_allclose(values, expected, rtol=1e-9)
                    self.assertEqual(vectors.shape, start.shape)
                    flat = vectors.reshape(-1, 3)
                    npt.assert_allclose(
                        flat.conj().T @ flat, np.eye(3), rtol=0, atol=1e-12
                    )
                    npt.assert_allclose(matrix @ flat, flat * values, atol=1e-3)

    def test_shift_is_the_lowest_eigenvalue_at_a_converged_start(self):
        for is_complex, (A, left_env, right_env, matrix) in self.problems.items():
            values, vectors = lin.eigh(matrix, subset_by_index=[0, 2])
            build = one_site._mode_block_preconditioner
            with (
                self.subTest(is_complex=is_complex),
                mock.patch.object(
                    one_site, "_mode_block_preconditioner", side_effect=build
                ) as calls,
            ):
                one_site._solve_local_eigen_one_site(
                    1,
                    A,
                    left_env,
                    right_env,
                    vectors.reshape(4, 6, 5, 3),
                    0,
                    _SweepStats(),
                )
                self.assertAlmostEqual(calls.call_args.args[2], values[0], places=9)

    def test_missed_tolerance_is_counted(self):
        A, left_env, right_env, _ = self.problems[False]
        start = np.random.default_rng(9).standard_normal((4, 6, 5, 2))
        stats = _SweepStats()
        with (
            mock.patch.object(one_site, "_LOBPCG_MAX_ITERATIONS", 2),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error")
            one_site._solve_local_eigen_one_site(
                1, A, left_env, right_env, start, 0, stats
            )
        self.assertEqual((stats.local_solves, stats.local_inexact), (1, 1))

    def test_preconditioner_inverts_the_shifted_blocks(self):
        """Holds for a shift below the eigenvalues of the blocks."""
        for is_complex, problem in self.problems.items():
            with self.subTest(is_complex=is_complex):
                blocks = self._mode_blocks(problem[3])
                shift = lin.eigvalsh(blocks)[0] - 1.0
                product = self._preconditioner(problem, shift) @ (
                    blocks - shift * np.eye(len(blocks))
                )
                npt.assert_allclose(product, np.eye(len(blocks)), rtol=0, atol=1e-10)

    def test_preconditioner_is_positive_definite_inside_the_spectrum(self):
        for is_complex, problem in self.problems.items():
            with self.subTest(is_complex=is_complex):
                shift = lin.eigvalsh(self._mode_blocks(problem[3]))[60]
                preconditioner = self._preconditioner(problem, shift)
                npt.assert_allclose(
                    preconditioner, preconditioner.conj().T, rtol=0, atol=1e-12
                )
                self.assertGreater(lin.eigvalsh(preconditioner)[0], 0.0)


class TestLocalGeneralEigenproblem(unittest.TestCase):
    """The one-site eigenproblem of a general operator at one site."""

    def setUp(self):
        """The eigenvalues of the matrix are 1, 3 +- 1j and 4 to 7."""
        rng = np.random.default_rng(0)
        self.matrix = lin.block_diag([[1.0]], [[3.0, 1.0], [-1.0, 3.0]], *range(4, 8))
        change = np.eye(7) + 0.1 * rng.standard_normal((7, 7))
        self._set_matrix(change @ self.matrix @ lin.inv(change))
        self.environment = [np.ones((1, 1, 1))]

    def _set_matrix(self, matrix):
        """Make ``matrix`` the local operator at the first site."""
        # the second site has mode 1 and leaves the matrix as it is
        self.matrix = matrix
        self.A = tensor_train.TensorTrain(
            [matrix[None, :, :, None], np.ones((1, 1, 1, 1))]
        )

    def _solve(self, start, num_eigenpairs, direct_solve_size=500):
        """The local solution with flattened states."""
        values, basis, coefficients = one_site._solve_local_general_eigen_one_site(
            0,
            self.A,
            self.environment,
            self.environment,
            start.reshape(1, len(self.matrix), 1, -1),
            num_eigenpairs,
            direct_solve_size,
            _SweepStats(),
        )
        return values, basis.reshape(len(self.matrix), -1), coefficients

    def test_completes_a_conjugate_pair(self):
        start = np.random.default_rng(1).standard_normal((7, 2))
        for direct_solve_size in (500, 0):
            with self.subTest(direct_solve_size=direct_solve_size):
                values, basis, coefficients = self._solve(start, 2, direct_solve_size)
                npt.assert_allclose(values, [1, 3 + 1j], atol=1e-9)
                self.assertTrue(np.isrealobj(basis))
                self.assertEqual(basis.shape, (7, 3))
                npt.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
                vectors = basis @ coefficients
                npt.assert_allclose(self.matrix @ vectors, vectors * values, atol=1e-8)

    def test_leaves_problems_too_small_for_arpack_to_the_direct_solve(self):
        start = np.random.default_rng(2).standard_normal((7, 7))
        for num_eigenpairs in (4, 5, 6, 7):
            with self.subTest(num_eigenpairs=num_eigenpairs):
                values, _, _ = self._solve(
                    start[:, :num_eigenpairs], num_eigenpairs, direct_solve_size=0
                )
                expected = [1, 3 + 1j, 3 - 1j, 4, 5, 6, 7][:num_eigenpairs]
                npt.assert_allclose(values, expected, atol=1e-8)

    def test_iterative_solve_of_a_large_problem(self):
        """Every number of eigenpairs, those that cut a conjugate pair included."""
        rng = np.random.default_rng(3)
        self._set_matrix(np.diag(np.arange(200.0)) + rng.standard_normal((200, 200)))
        spectrum = lin.eigvals(self.matrix)
        order = np.lexsort((spectrum.imag < 0, np.abs(spectrum.imag), spectrum.real))
        self.assertGreater(np.count_nonzero(spectrum[order[:8]].imag), 2)
        for num_eigenpairs in range(1, 9):
            with self.subTest(num_eigenpairs=num_eigenpairs):
                start = rng.standard_normal((200, num_eigenpairs))
                values, basis, coefficients = self._solve(start, num_eigenpairs, 0)
                expected = spectrum[order[:num_eigenpairs]]
                npt.assert_allclose(values, expected, rtol=0, atol=1e-7)
                vectors = basis @ coefficients
                npt.assert_allclose(self.matrix @ vectors, vectors * values, atol=1e-6)

    def test_start_with_vanishing_eigenvalues(self):
        """A real vector has the Ritz value zero for a skew-symmetric matrix."""
        rng = np.random.default_rng(4)
        matrix = rng.standard_normal((80, 80))
        self._set_matrix(matrix - matrix.T)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            values, _, _ = self._solve(np.eye(80)[:, :1], 1, direct_solve_size=0)
        npt.assert_allclose(values.real, 0, atol=1e-7)
        spectrum = lin.eigvals(self.matrix)
        self.assertLess(np.abs(spectrum - values[0]).min(), 1e-7)

    def test_keeps_an_invariant_start(self):
        """The start stays although the operator has lower eigenvalues."""
        values, vectors = lin.eig(self.matrix)
        kept = np.argsort(values.real)[-2:]
        for noise, expected in ((1e-9, [6, 7]), (1e-3, [1, 3 + 1j])):
            start = vectors[:, kept].real + noise * np.eye(7)[:, :2]
            with self.subTest(noise=noise):
                npt.assert_allclose(self._solve(start, 2)[0], expected, atol=1e-6)

    def test_refines_a_nearly_invariant_start(self):
        """The eigenvalues in the span of the start are off by about 1e-7."""
        values, vectors = lin.eig(self.matrix)
        start = vectors[:, np.argsort(values.real)[:1]].real + 1e-7 * np.eye(7)[:, :1]
        ritz_value = (start.T @ self.matrix @ start / (start.T @ start)).item()
        self.assertGreater(abs(ritz_value - 1), 1e-9)
        for direct_solve_size in (500, 0):
            with self.subTest(direct_solve_size=direct_solve_size):
                values, _, _ = self._solve(start, 1, direct_solve_size)
                npt.assert_allclose(values, [1], rtol=0, atol=1e-12)

    def test_operator_norm(self):
        """The norm equals that of the explicit matrix."""
        A = _general_chain([2, 3, 2], 4, True)
        x = tensor_train.rand([2, 3, 2], ranks=2, seed=0)
        left_env, right_env = [None] * 3, [None] * 3
        for k in range(2):
            prepare_left_environment(k, left_env, x, x, A)
        for k in (2, 1):
            prepare_right_environment(k, right_env, x, x, A)
        matrix = one_site.local_explicit_matrix_one_site(1, left_env, right_env, A)
        norm = one_site._local_operator_norm(left_env[1], A.cores[1], right_env[1])
        self.assertAlmostEqual(norm / lin.norm(matrix), 1, places=12)


if __name__ == "__main__":
    unittest.main()
