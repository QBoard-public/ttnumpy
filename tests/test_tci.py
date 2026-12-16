# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the tci driver."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import numpy.testing as npt
from tci_test_utils import RATIONAL_DIMS, dense, rational

from ttnumpy import tensor_train
from ttnumpy.interpolation import black_box, tci, tci_form


def _two_deltas(indices) -> float:
    """1 at the all-zero and the all-one configuration, 0 elsewhere."""
    return float(all(i == 0 for i in indices) or all(i == 1 for i in indices))


def _quantics_peak(indices) -> float:
    """0.1 plus a Gaussian peak of width 0.005 at x = 0.3, x read from the bits."""
    x = sum(bit / 2.0 ** (position + 1) for position, bit in enumerate(indices))
    return 0.1 + np.exp(-(((x - 0.3) / 0.005) ** 2))


def _heaviside_corner(indices) -> float:
    """1 plus the product of Heaviside steps at 0, on ten nodes per variable.

    The nodes span [-1, 1] and miss 0, so the product is 1 where every
    variable is positive and 0 elsewhere.
    """
    nodes = np.linspace(-1.0, 1.0, 10)
    return 1.0 + float(all(nodes[i] > 0.0 for i in indices))


def _gaussian(indices) -> float:
    """exp(-|x - c|^2) on six nodes in [0, 1] per site, c at nodes (1, 4, 2, 3, 0)."""
    nodes = np.linspace(0.0, 1.0, 6)
    x = nodes[list(indices)] - nodes[[1, 4, 2, 3, 0]]
    return float(np.exp(-x @ x))


def _product(indices) -> float:
    """x1 x2 x3 x4 x5 on six nodes in [0, 1] per site, zero where an index is 0."""
    return float(np.prod(np.linspace(0.0, 1.0, 6)[list(indices)]))


def _train_error(tensor_ci: tci_form.TensorCI, full: np.ndarray) -> float:
    """Largest deviation of the contracted train from ``full``."""
    return np.abs(tensor_ci.to_tensor_train().get_full_tensor() - full).max()


class TestTci(unittest.TestCase):
    """The driver sweeps until the ranks settle within the error threshold."""

    def test_finds_ranks_above_the_local_dimension(self):
        """The middle ranks, 10, exceed d = 6 and take more than one half-sweep.

        The first half-sweep exhausts slices of six columns, with zero error.
        """
        error_threshold = 1e-12
        full = dense(rational, RATIONAL_DIMS)

        tensor_ci, info = tci.tci(
            rational, RATIONAL_DIMS, [[0] * 5], error_threshold, return_info=True
        )

        self.assertTrue(info.converged)
        self.assertEqual(info.num_half_sweeps_run, 3)
        self.assertEqual(info.max_ranks, (6, 10, 10))
        self.assertEqual(info.pivot_errors[0], 0.0)
        self.assertLessEqual(max(info.pivot_errors[1:]), error_threshold)
        self.assertEqual(tensor_ci.pivots.ranks, [1, 6, 10, 10, 6, 1])
        error = np.abs(tensor_ci.to_tensor_train().get_full_tensor() - full).max()
        self.assertLess(error, 10 * error_threshold * np.abs(full).max())

    def test_reproduces_an_exactly_low_rank_train(self):
        train = tensor_train.rand([3, 4, 3, 4, 3], ranks=4, seed=7)
        full = train.get_full_tensor()

        tensor_ci, info = tci.tci(
            black_box.tt_as_black_box(train),
            (3, 4, 3, 4, 3),
            [[0] * 5],
            1e-12,
            return_info=True,
        )

        self.assertTrue(info.converged)
        self.assertEqual(tensor_ci.pivots.ranks, [1, 3, 4, 4, 3, 1])
        npt.assert_allclose(
            tensor_ci.to_tensor_train().get_full_tensor(), full, rtol=1e-10, atol=1e-12
        )

    def test_the_error_threshold_is_relative_to_the_sampled_values(self):
        """Scaling by a power of two is exact, so the runs match pivot for pivot."""
        small, small_info = tci.tci(
            rational, RATIONAL_DIMS, [[0] * 5], return_info=True
        )
        large, large_info = tci.tci(
            lambda idx: 2.0**40 * rational(idx),
            RATIONAL_DIMS,
            [[0] * 5],
            return_info=True,
        )

        for bond in range(1, 5):
            with self.subTest(bond=bond):
                self.assertEqual(large.pivots.left(bond), small.pivots.left(bond))
                self.assertEqual(large.pivots.right(bond), small.pivots.right(bond))
        self.assertEqual(large_info.pivot_errors, small_info.pivot_errors)

    def test_single_precision_and_complex_values(self):
        nodes = np.linspace(-1.0, 1.0, 8)
        cases = {
            # the default error_threshold, 1e-7, lies below float32 precision
            "float32": (
                lambda idx: np.float32(np.sin(sum(nodes[i] for i in idx))),
                1e-5,
            ),
            "complex": (
                lambda idx: np.exp(1j * sum(nodes[i] for i in idx))
                + np.exp(2j * sum(nodes[i] for i in idx)),
                1e-7,
            ),
        }
        for name, (function, error_threshold) in cases.items():
            with self.subTest(values=name):
                tensor_ci, info = tci.tci(
                    function, (8, 8, 8, 8), [[0] * 4], error_threshold, return_info=True
                )
                self.assertTrue(info.converged)
                self.assertEqual(tensor_ci.pivots.ranks, [1, 2, 2, 2, 1])

    def test_a_binding_max_rank_is_reported_as_not_converged(self):
        """Rank 3 is below the 10 that the error threshold needs."""
        error_threshold = 1e-12
        with self.assertLogs("ttnumpy", level="WARNING"):
            tensor_ci, info = tci.tci(
                rational,
                RATIONAL_DIMS,
                [[0] * 5],
                error_threshold,
                max_rank=3,
                return_info=True,
            )

        self.assertLessEqual(max(tensor_ci.pivots.ranks), 3)
        self.assertFalse(info.converged)
        self.assertGreater(info.pivot_errors[-1], error_threshold)

    def test_converges_while_the_pivots_keep_changing(self):
        """Pivots that keep changing between half-sweeps do not block convergence."""
        rng = np.random.default_rng(8)
        coarse, fine = np.linspace(-1.0, 1.0, 5), np.linspace(0.0, 1.0, 16)
        cases = [
            (
                "tied entries",
                lambda idx: np.exp(-sum(coarse[i] ** 2 for i in idx))
                + 0.1 * np.cos(sum(coarse[i] for i in idx)),
                5,
                5,
                [1, 3, 3, 3, 3, 1],
            ),
            (
                "no ties",
                lambda idx: np.exp(-sum(fine[i] ** 2 for i in idx))
                * np.cos(5.0 * sum(fine[i] for i in idx))
                + 0.1 * np.prod([fine[i] + 0.5 for i in idx]),
                16,
                6,
                [1, 3, 3, 3, 3, 3, 1],
            ),
        ]
        for name, function, dim, n_sites, ranks in cases:
            with self.subTest(case=name):
                tensor_ci, info = tci.tci(
                    function,
                    (dim,) * n_sites,
                    [[dim // 2] * n_sites],
                    1e-10,
                    return_info=True,
                )
                self.assertTrue(info.converged)
                self.assertEqual(tensor_ci.pivots.ranks, ranks)
                train = tensor_ci.to_tensor_train()
                for index in rng.integers(0, dim, size=(200, n_sites)):
                    self.assertAlmostEqual(
                        train.get_element(list(index)), function(tuple(index)), 12
                    )

    def test_converges_when_ranks_fall_without_growing(self):
        """The last half-sweep lowers ranks and raises none.

        exp of a random train on [3]^10. Within 20 half-sweeps no two in a row
        leave equal ranks.
        """
        dims = [3] * 10
        values = tensor_train.rand(dims, ranks=3, seed=5).get_full_tensor()
        full = np.exp(3.0 * values / np.abs(values).max())
        error_threshold = 1e-8

        def run(max_half_sweeps):
            return tci.tci(
                lambda idx: float(full[idx]),
                dims,
                [[0] * 10],
                error_threshold,
                max_half_sweeps=max_half_sweeps,
                return_info=True,
            )

        tensor_ci, info = run(20)
        with self.assertLogs("ttnumpy", level="WARNING"):
            before, _ = run(info.num_half_sweeps_run - 1)

        self.assertTrue(info.converged)
        self.assertEqual(info.num_half_sweeps_run, 5)
        ranks, ranks_before = tensor_ci.pivots.ranks, before.pivots.ranks
        self.assertNotEqual(ranks, ranks_before)
        self.assertTrue(all(a <= b for a, b in zip(ranks, ranks_before)))
        self.assertLess(
            _train_error(tensor_ci, full), 2 * error_threshold * np.abs(full).max()
        )

    def test_running_out_of_half_sweeps_is_reported(self):
        """One half-sweep leaves the ranks at d = 6, below the true 10."""
        with self.assertLogs("ttnumpy", level="WARNING"):
            _, info = tci.tci(
                rational,
                RATIONAL_DIMS,
                [[0] * 5],
                1e-12,
                max_half_sweeps=1,
                return_info=True,
            )

        self.assertFalse(info.converged)
        self.assertEqual(info.num_half_sweeps_run, 1)

    def test_returns_the_tensor_ci_alone_unless_info_is_asked_for(self):
        result = tci.tci(rational, RATIONAL_DIMS, [[0] * 5])
        self.assertIsInstance(result, tci_form.TensorCI)

    def test_uses_a_given_black_box_as_it_is(self):
        box = black_box.BlackBox(rational)

        tensor_ci = tci.tci(box, RATIONAL_DIMS, [[0] * 5])

        self.assertIs(tensor_ci.box, box)

    def test_a_batched_box_gives_the_run_of_the_unbatched_one(self):
        """The values are read from one array, so both boxes see equal values."""
        full = dense(rational, RATIONAL_DIMS)
        boxes = [
            black_box.BlackBox(lambda idx: full[idx]),
            black_box.BlackBox(
                lambda configurations: full[tuple(configurations.T)], batched=True
            ),
        ]

        outcomes = []
        for box in boxes:
            tensor_ci, info = tci.tci(
                box, RATIONAL_DIMS, [[0] * 5, [5] * 5], 1e-10, return_info=True
            )
            tci.add_global_pivots(tensor_ci, [[2, 4, 1, 3, 0]], 1e-12)
            found = tci.find_pivots(box, RATIONAL_DIMS, tensor_ci, 1e-14, seed=0)
            pivots = [tensor_ci.pivots.left(bond) for bond in range(1, 5)]
            outcomes.append((info, pivots, found, box.n_evals, box.n_requests))

        self.assertEqual(outcomes[1], outcomes[0])

    def test_a_rook_search_reads_part_of_the_grid(self):
        """On two sites the slice is the whole 200 by 200 grid, all of which
        the full search reads."""
        nodes = np.linspace(0.0, 1.0, 200)

        def function(idx) -> float:
            return 1.0 / (1.0 + nodes[idx[0]] ** 2 + nodes[idx[1]] ** 2)

        full = dense(function, (200, 200))
        tensor_ci, info = tci.tci(
            function,
            (200, 200),
            [[0, 0]],
            1e-10,
            pivot_search="rook",
            seed=0,
            return_info=True,
        )

        self.assertTrue(info.converged)
        self.assertEqual(tensor_ci.pivots.ranks, [1, 7, 1])
        self.assertLess(_train_error(tensor_ci, full), 1e-10)
        self.assertLess(tensor_ci.box.n_evals, 200**2 / 4)

    def test_the_seed_fixes_a_rook_run(self):
        runs = [
            tci.tci(rational, RATIONAL_DIMS, [[0] * 5], pivot_search="rook", seed=3)
            for _ in range(2)
        ]
        for bond in range(1, len(RATIONAL_DIMS)):
            with self.subTest(bond=bond):
                self.assertEqual(runs[0].pivots.left(bond), runs[1].pivots.left(bond))
                self.assertEqual(runs[0].pivots.right(bond), runs[1].pivots.right(bond))
        self.assertEqual(runs[0].box.n_requests, runs[1].box.n_requests)

    def test_starts_from_every_initial_pivot(self):
        """From one delta the other is missed; from both, the train is exact."""
        dims = (2,) * 6
        full = dense(_two_deltas, dims)

        one = tci.tci(_two_deltas, dims, [[0] * 6])
        both = tci.tci(_two_deltas, dims, [[0] * 6, [1] * 6])

        self.assertEqual(_train_error(one, full), 1.0)
        self.assertEqual(both.pivots.ranks, [1, 2, 2, 2, 2, 2, 1])
        self.assertLess(_train_error(both, full), 1e-12)

    def test_rejects_initial_pivots_where_the_tensor_vanishes(self):
        nodes = np.linspace(0.0, 1.0, 4)

        def product(indices) -> float:
            return float(np.prod(nodes[list(indices)]))

        with self.assertRaises(ValueError):
            tci.tci(product, (4, 4, 4), [[0, 0, 0], [0, 1, 2]])
        tensor_ci = tci.tci(product, (4, 4, 4), [[0, 0, 0], [1, 1, 1]])

        self.assertEqual(tensor_ci.pivots.ranks, [1, 1, 1, 1])

    def test_rejects_invalid_arguments_before_evaluating(self):
        for dims, initial_pivots, options in [
            (RATIONAL_DIMS, [[0] * 5], {"error_threshold": -1.0}),
            (RATIONAL_DIMS, [[0] * 5], {"error_threshold": float("nan")}),
            (RATIONAL_DIMS, [[0] * 5], {"max_rank": 0}),
            (RATIONAL_DIMS, [[0] * 5], {"max_half_sweeps": 0}),
            (RATIONAL_DIMS, [[0] * 5], {"pivot_search": "partial"}),
            (RATIONAL_DIMS, [[0] * 4], {}),
            (RATIONAL_DIMS, [], {}),
            (RATIONAL_DIMS, [[0] * 5, [0] * 4], {}),
            (RATIONAL_DIMS, [[0, 0, 0, 0, 6]], {}),
            # the two-site slices around a site of dimension 1 cannot grow a rank
            ((6, 1, 6, 6, 6), [[0] * 5], {}),
        ]:
            with self.subTest(
                dims=dims, initial_pivots=initial_pivots, options=options
            ):
                box = black_box.BlackBox(rational)
                with self.assertRaises(ValueError):
                    tci.tci(box, dims, initial_pivots, **options)
                self.assertEqual(box.n_evals, 0)

    def test_rejects_initial_pivots_that_are_not_integer_sequences(self):
        """A flat list is the single configuration of an older signature."""
        box = black_box.BlackBox(rational)
        for initial_pivots in ([[0.5] * 5], [0] * 5):
            with self.subTest(initial_pivots=initial_pivots):
                with self.assertRaises(TypeError):
                    tci.tci(box, RATIONAL_DIMS, initial_pivots)
        self.assertEqual(box.n_evals, 0)


class TestAddGlobalPivots(unittest.TestCase):
    """Global pivots reach features that 2-site sweeps alone miss."""

    def test_recovers_a_delta_that_tci_missed(self):
        """The two-delta example of the reference, Appendix B.3.5."""
        dims = (2,) * 6
        full = dense(_two_deltas, dims)
        tensor_ci = tci.tci(_two_deltas, dims, [[0] * 6])
        self.assertEqual(_train_error(tensor_ci, full), 1.0)

        result, info = tci.add_global_pivots(tensor_ci, [[1] * 6], return_info=True)

        self.assertIs(result, tensor_ci)
        self.assertTrue(info.converged)
        self.assertLess(_train_error(tensor_ci, full), 1e-12)

    def test_a_rook_search_recovers_the_delta_too(self):
        dims = (2,) * 6
        full = dense(_two_deltas, dims)
        tensor_ci = tci.tci(_two_deltas, dims, [[0] * 6], pivot_search="rook", seed=0)
        self.assertEqual(_train_error(tensor_ci, full), 1.0)

        tci.add_global_pivots(tensor_ci, [[1] * 6], pivot_search="rook", seed=0)

        self.assertLess(_train_error(tensor_ci, full), 1e-12)

    def test_any_pivot_in_the_upper_region_of_a_step_recovers_it(self):
        """1 + H(x1) H(x2) H(x3), started where every variable is negative.

        Every 2-site slice through the start pins one variable to a negative
        node, so no slice reaches the region where all three are positive and
        tci converges on the constant 1.
        """
        dims = (10,) * 3
        full = dense(_heaviside_corner, dims)
        for pivot in ([9, 9, 9], [5, 6, 8], [5, 5, 5]):
            with self.subTest(pivot=pivot):
                tensor_ci, info = tci.tci(
                    _heaviside_corner, dims, [[0, 0, 0]], return_info=True
                )
                self.assertTrue(info.converged)
                self.assertEqual(_train_error(tensor_ci, full), 1.0)

                tci.add_global_pivots(tensor_ci, [pivot])

                self.assertEqual(tensor_ci.pivots.ranks, [1, 2, 2, 1])
                self.assertLess(_train_error(tensor_ci, full), 1e-12)

    def test_sweeps_grow_a_peak_from_one_pivot(self):
        """Inserting the centre of the peak gives rank 2; the sweeps grow it."""
        dims = (2,) * 10
        full = dense(_quantics_peak, dims)
        tensor_ci = tci.tci(_quantics_peak, dims, [[0] * 10])
        self.assertGreater(_train_error(tensor_ci, full), 0.5)
        # 307 / 1024 is the grid point nearest x = 0.3
        centre = [int(bit) for bit in np.binary_repr(307, 10)]

        tci.add_global_pivots(tensor_ci, [centre])

        self.assertGreater(max(tensor_ci.pivots.ranks), 2)
        self.assertLess(_train_error(tensor_ci, full), 1e-6 * np.abs(full).max())

    def test_zero_and_repeated_proposals_add_nothing(self):
        dims = (2,) * 6
        full = dense(_two_deltas, dims)
        tensor_ci = tci.tci(_two_deltas, dims, [[0] * 6, [1] * 6])
        ranks = tensor_ci.pivots.ranks

        tci.add_global_pivots(tensor_ci, [[0, 1, 0, 1, 0, 1], [1] * 6, [1] * 6])

        self.assertEqual(tensor_ci.pivots.ranks, ranks)
        self.assertLess(_train_error(tensor_ci, full), 1e-12)

    def test_returns_the_form_alone_unless_info_is_asked_for(self):
        tensor_ci = tci.tci(rational, RATIONAL_DIMS, [[0] * 5])

        self.assertIs(tci.add_global_pivots(tensor_ci, [[5] * 5]), tensor_ci)

    def test_rejects_invalid_arguments_before_evaluating(self):
        tensor_ci = tci.tci(rational, RATIONAL_DIMS, [[0] * 5])
        n_evals = tensor_ci.box.n_evals
        for configurations, options in [
            ([], {}),
            ([[0] * 4], {}),
            ([[0, 0, 0, 0, 6]], {}),
            ([[5] * 5], {"error_threshold": -1.0}),
            ([[5] * 5], {"max_rank": 0}),
            ([[5] * 5], {"max_half_sweeps": 0}),
            ([[5] * 5], {"pivot_search": "partial"}),
        ]:
            with self.subTest(configurations=configurations, options=options):
                with self.assertRaises(ValueError):
                    tci.add_global_pivots(tensor_ci, configurations, **options)
        with self.assertRaises(TypeError):
            tci.add_global_pivots(tensor_ci, [[0.5] * 5])
        self.assertEqual(tensor_ci.box.n_evals, n_evals)


class TestFindPivots(unittest.TestCase):
    """The search climbs |F| or |F - F~| from the best random configurations."""

    def test_finds_a_start_where_the_tensor_vanishes_at_zero(self):
        with self.assertRaises(ValueError):
            tci.tci(_product, RATIONAL_DIMS, [[0] * 5])

        scores, starts = tci.find_pivots(_product, RATIONAL_DIMS, seed=0)

        self.assertEqual(starts, [[5] * 5])
        self.assertEqual(scores, [1.0])
        tensor_ci = tci.tci(_product, RATIONAL_DIMS, starts)
        full = dense(_product, RATIONAL_DIMS)
        self.assertLess(_train_error(tensor_ci, full), 1e-12)

    def test_a_climb_reaches_the_maximum_from_one_random_configuration(self):
        """|F| has one maximum and rises towards it along every site."""
        for seed in range(5):
            with self.subTest(seed=seed):
                scores, starts = tci.find_pivots(
                    _gaussian, RATIONAL_DIMS, n_samples=1, n_climbs=1, seed=seed
                )

                self.assertEqual(starts, [[1, 4, 2, 3, 0]])
                self.assertEqual(scores, [1.0])

    def test_a_climb_reaches_the_largest_error_of_a_form(self):
        """The form interpolates rational, the error is the Gaussian."""
        tensor_ci = tci.tci(rational, RATIONAL_DIMS, [[0] * 5])

        def shifted(indices):
            return rational(indices) + _gaussian(indices)

        for seed in range(5):
            with self.subTest(seed=seed):
                errors, missed = tci.find_pivots(
                    shifted,
                    RATIONAL_DIMS,
                    tensor_ci=tensor_ci,
                    n_samples=1,
                    n_climbs=1,
                    seed=seed,
                )

                self.assertEqual(missed, [[1, 4, 2, 3, 0]])
                self.assertAlmostEqual(errors[0], 1.0, delta=1e-6)

    def test_finds_the_delta_that_tci_missed(self):
        dims = (2,) * 6
        full = dense(_two_deltas, dims)
        tensor_ci = tci.tci(_two_deltas, dims, [[0] * 6])
        pivots = [tensor_ci.pivots.left(bond) for bond in range(6)]

        errors, missed = tci.find_pivots(_two_deltas, dims, tensor_ci=tensor_ci)

        self.assertEqual((errors, missed), ([1.0], [[1] * 6]))
        self.assertEqual([tensor_ci.pivots.left(bond) for bond in range(6)], pivots)
        tci.add_global_pivots(tensor_ci, missed)
        self.assertLess(_train_error(tensor_ci, full), 1e-12)
        self.assertEqual(
            tci.find_pivots(_two_deltas, dims, tensor_ci=tensor_ci), ([], [])
        )

    def test_returns_each_end_point_once_in_decreasing_order_of_score(self):
        """Every site of the two-delta tensor is 0 or 1, so climbs end at 1 or 0."""
        scores, starts = tci.find_pivots(_two_deltas, (2,) * 6, n_climbs=20, seed=0)

        self.assertEqual(starts, [[1] * 6, [0] * 6])
        self.assertEqual(scores, [1.0, 1.0])
        scores, starts = tci.find_pivots(_gaussian, RATIONAL_DIMS, n_climbs=20)
        self.assertEqual(len(starts), 1)

    def test_scores_at_or_below_the_threshold_are_not_returned(self):
        """The threshold is relative to the largest modulus sampled, here 1."""

        def small_second_delta(indices):
            return _two_deltas(indices) * (1.0 if indices[0] == 0 else 1e-3)

        scores, starts = tci.find_pivots(
            small_second_delta, (2,) * 6, n_climbs=20, seed=0
        )
        self.assertEqual(starts, [[0] * 6, [1] * 6])

        scores, starts = tci.find_pivots(
            small_second_delta, (2,) * 6, error_threshold=1e-3, n_climbs=20, seed=0
        )
        self.assertEqual((scores, starts), ([1.0], [[0] * 6]))
        self.assertEqual(tci.find_pivots(lambda indices: 0.0, (2,) * 6), ([], []))

    def test_the_threshold_scales_by_the_moduli_the_form_sampled(self):
        """The form sampled rational at 0, where it is 1. The climb samples
        values below 0.1, and the error is 1e-4 at the centre of the Gaussian.
        """
        tensor_ci = tci.tci(rational, RATIONAL_DIMS, [[0] * 5])

        def shifted(indices):
            return rational(indices) + 1e-4 * _gaussian(indices)

        for threshold, expected in [(1e-3, []), (1e-5, [[1, 4, 2, 3, 0]])]:
            with self.subTest(threshold=threshold):
                box = black_box.BlackBox(shifted)
                _, missed = tci.find_pivots(
                    box,
                    RATIONAL_DIMS,
                    tensor_ci,
                    error_threshold=threshold,
                    n_samples=1,
                    n_climbs=1,
                    seed=0,
                )

                self.assertLess(box.max_modulus, 0.1)
                self.assertEqual(missed, expected)

    def test_the_seed_fixes_the_result(self):
        tensor_ci = tci.tci(rational, RATIONAL_DIMS, [[0] * 5])

        def shifted(indices):
            return rational(indices) + 1e-3 * _product(indices)

        first = tci.find_pivots(shifted, RATIONAL_DIMS, tensor_ci, seed=3)
        self.assertEqual(
            tci.find_pivots(shifted, RATIONAL_DIMS, tensor_ci, seed=3), first
        )

    def test_uses_a_given_black_box_as_it_is(self):
        tensor_ci = tci.tci(rational, RATIONAL_DIMS, [[0] * 5])
        n_evals = tensor_ci.box.n_evals

        tci.find_pivots(tensor_ci.box, RATIONAL_DIMS, tensor_ci, n_samples=10)

        self.assertGreater(tensor_ci.box.n_evals, n_evals)

    def test_rejects_invalid_arguments_before_evaluating(self):
        tensor_ci = tci.tci(rational, RATIONAL_DIMS, [[0] * 5])
        box = black_box.BlackBox(rational)
        for dims, options in [
            ((6,), {}),
            ((6, 1, 6), {}),
            ((6,) * 4, {"tensor_ci": tensor_ci}),
            ((6,) * 6, {"tensor_ci": tensor_ci}),
            (RATIONAL_DIMS, {"error_threshold": -1.0}),
            (RATIONAL_DIMS, {"error_threshold": float("nan")}),
            (RATIONAL_DIMS, {"n_samples": 0}),
            (RATIONAL_DIMS, {"n_climbs": 0}),
            (RATIONAL_DIMS, {"n_samples": 3, "n_climbs": 4}),
        ]:
            with self.subTest(dims=dims, options=options):
                with self.assertRaises(ValueError):
                    tci.find_pivots(box, dims, **options)
        with self.assertRaises(TypeError):
            tci.find_pivots(box, (6.0,) * 5)
        self.assertEqual(box.n_evals, 0)


def _bump_train() -> tensor_train.TensorTrain:
    """1 plus a Gaussian of width 0.03 centred at 0.7 in each of four variables.

    32 nodes in [0, 1] per variable. Node 22 lies at 0.71, the nearest to the
    centre. Away from it the Gaussian vanishes to rounding.
    """
    factor = np.exp(-(((np.linspace(0.0, 1.0, 32) - 0.7) / 0.03) ** 2))
    ones = tensor_train.TensorTrain([np.ones((1, 32, 1, 1))] * 4)
    return ones + tensor_train.TensorTrain([factor.reshape(1, 32, 1, 1)] * 4)


class TestElementwise(unittest.TestCase):
    """A function of trains is interpolated through the cores of the trains."""

    NODES = np.linspace(0.0, 1.0, 64)

    def _field(self, function) -> tensor_train.TensorTrain:
        """``function(x, y)`` on 64 by 64 nodes, as a two-core train."""
        values = function(self.NODES[:, None], self.NODES[None, :])
        return tensor_train.tt_svd(values, error=1e-12)

    def test_a_function_of_two_trains(self):
        depth = self._field(lambda x, y: 1.0 + 0.5 * np.sin(3 * x) * np.cos(2 * y))
        momentum = self._field(lambda x, y: np.sin(x + y))
        full = momentum.matricize() / depth.matricize()

        result = tci.elementwise(lambda h, hu: hu / h, [depth, momentum], 1e-10)

        self.assertIsInstance(result, tensor_train.TensorTrain)
        self.assertLess(np.abs(result.matricize() - full).max(), 1e-9)

    def test_calls_the_function_with_one_batch_per_train(self):
        """The trains are contracted from their cores, never entry by entry."""
        depth = self._field(lambda x, y: 1.0 + x * y)
        batches = []

        def function(values):
            batches.append(values.shape)
            return np.sqrt(values)

        with patch.object(
            tensor_train.TensorTrain, "get_element", side_effect=AssertionError
        ):
            tci.elementwise(function, [depth], 1e-10)

        self.assertTrue(all(len(shape) == 1 for shape in batches))
        self.assertLess(len(batches), sum(shape[0] for shape in batches))

    def test_starts_where_the_function_does_not_vanish(self):
        """sin(3x) y is zero at the all-zero configuration, where tci raises."""
        x = self._field(lambda x, y: x + 0.0 * y)
        y = self._field(lambda x, y: 0.0 * x + y)
        full = np.sin(3 * x.matricize()) * y.matricize()

        result = tci.elementwise(lambda a, b: np.sin(3 * a) * b, [x, y], 1e-10)

        self.assertLess(np.abs(result.matricize() - full).max(), 1e-9)

    def test_finds_a_bump_that_a_start_at_zero_misses(self):
        """The bump lies on the pivots of the input, not on a slice through 0."""
        bump = _bump_train()
        cores = [core[:, :, 0, :] for core in bump.cores]
        exact = np.exp(bump.get_element([22] * 4))
        from_zero = tci.tci(
            black_box.BlackBox(
                lambda c: np.exp(black_box._prefix_products(cores, c)[:, 0]),
                batched=True,
            ),
            [32] * 4,
            [[0] * 4],
            1e-8,
        ).to_tensor_train()

        result = tci.elementwise(np.exp, [bump], 1e-8)

        npt.assert_allclose(from_zero.get_element([22] * 4), np.e, rtol=1e-12)
        npt.assert_allclose(result.get_element([22] * 4), exact, rtol=1e-8)

    def test_a_zero_train_adds_no_start(self):
        depth = self._field(lambda x, y: 1.0 + x * y)
        full = np.sqrt(depth.matricize())

        result = tci.elementwise(
            lambda h, hu: np.abs(hu) / h + np.sqrt(h), [depth, 0.0 * depth], 1e-10
        )

        self.assertLess(np.abs(result.matricize() - full).max(), 1e-9)

    def test_passes_the_run_settings_to_tci(self):
        """Rook search reads part of the 64 by 64 grid that full search reads."""
        depth = self._field(lambda x, y: 1.0 / (1.0 + x**2 + y**2))
        read = {}
        for search in ("full", "rook"):
            sizes = []

            def function(values, sizes=sizes):
                sizes.append(values.size)
                return values

            _, info = tci.elementwise(
                function, [depth], 1e-10, pivot_search=search, seed=0, return_info=True
            )
            self.assertIsInstance(info, tci.TCIInfo)
            read[search] = sum(sizes)

        self.assertGreaterEqual(read["full"], 64**2)
        self.assertLess(read["rook"], read["full"] / 2)

    def test_raises_when_the_function_vanishes_at_every_start(self):
        depth = self._field(lambda x, y: 1.0 + x * y)
        with self.assertRaises(ValueError):
            tci.elementwise(lambda h: 0.0 * h, [depth])

    def test_rejects_invalid_arguments_before_calling_the_function(self):
        depth = self._field(lambda x, y: 1.0 + x * y)
        function = Mock(side_effect=np.sqrt)
        operator = tensor_train.TensorTrain([np.ones((1, 2, 2, 1))] * 2)
        for trains, options in [
            ([], {}),
            ([depth, tensor_train.tt_svd(np.ones((64, 32)))], {}),
            (
                [
                    tensor_train.TensorTrain(
                        [np.ones((1, 64, 1, 1)), np.ones((1, 1, 1, 1))]
                    )
                ],
                {},
            ),
            ([depth], {"error_threshold": -1.0}),
            ([depth], {"pivot_search": "partial"}),
        ]:
            with self.subTest(n_trains=len(trains), options=options):
                with self.assertRaises(ValueError):
                    tci.elementwise(function, trains, **options)
        with self.assertRaises(tensor_train.WrongTTType):
            tci.elementwise(function, [operator])
        function.assert_not_called()


if __name__ == "__main__":
    unittest.main()
