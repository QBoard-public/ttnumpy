# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the TCI form: pivot bookkeeping and contraction into a tensor train.

The nesting cases come from Table 1 of SciPost Phys. 18, 104 (2025), together
with the two ways of breaking it that the paper names in the surrounding text.
Tensors are seeded, since the train is compared entry by entry against the
tensor it interpolates.
"""

import itertools
import unittest

import numpy as np
import numpy.testing as npt
from tci_test_utils import RATIONAL_DIMS, dense, dense_box, rational

from ttnumpy import tensor_train
from ttnumpy.interpolation import black_box, sweeps, tci, tci_form

RTOL = 1e-10
ATOL = 1e-12

#: Table 1 of the paper: one (left, right) pair per internal bond, bonds 1 to 4.
TABLE_1 = [
    ([(1,)], [(1, 0, 0, 1)]),
    ([(1, 0), (1, 1)], [(0, 0, 1), (1, 0, 1)]),
    ([(1, 1, 0), (1, 0, 1)], [(0, 1), (1, 1)]),
    ([(1, 1, 0, 0)], [(1,)]),
]

#: Dimensions of the five sites of Table 1.
TABLE_1_DIMS = (2, 2, 2, 2, 2)


def _table_1_with(bond, row, column):
    """Table 1 with one extra row and column pivot at ``bond``."""
    bonds = [(list(left), list(right)) for left, right in TABLE_1]
    bonds[bond - 1][0].append(row)
    bonds[bond - 1][1].append(column)
    return tci_form.PivotLists(bonds)


def _slice_configurations(pivots: tci_form.PivotLists, dims) -> list:
    """Every configuration of every ``T_s`` the pivots define."""
    return [
        left + (value,) + right
        for site, dim in enumerate(dims)
        for left, value, right in itertools.product(
            pivots.left(site), range(dim), pivots.right(site + 1)
        )
    ]


class TestSplitConfiguration(unittest.TestCase):
    """A configuration is cut at every bond into halves that rejoin to it."""

    def test_halves_rejoin_at_every_bond(self):
        configuration = (1, 0, 2, 1)
        lefts, rights = tci_form.split_configuration(configuration)

        self.assertEqual(len(lefts), len(configuration) + 1)
        for bond, (head, tail) in enumerate(zip(lefts, rights)):
            with self.subTest(bond=bond):
                self.assertEqual(head + tail, configuration)
                self.assertEqual(len(head), bond)

    def test_outer_bonds_are_empty(self):
        lefts, rights = tci_form.split_configuration([3, 1])
        self.assertEqual(lefts[0], ())
        self.assertEqual(rights[-1], ())

    def test_numpy_integers_are_normalized(self):
        """Pivot indices arrive from NumPy, and tuples of them must compare equal."""
        lefts, _ = tci_form.split_configuration(np.array([1, 0, 2]))
        self.assertEqual(lefts[2], (1, 0))
        for index in lefts[2]:
            self.assertNotIsInstance(index, np.integer)


class TestSiteExtension(unittest.TestCase):
    """Extension order fixes the row and column order of a two-site slice."""

    def test_append_site_varies_the_new_site_fastest(self):
        rows = tci_form.append_site([(0,), (1,), (2,)], 2)
        self.assertEqual(rows, [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)])

    def test_prepend_site_varies_the_multi_index_fastest(self):
        columns = tci_form.prepend_site([(0,), (1,), (2,)], 2)
        self.assertEqual(columns, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])

    def test_extension_multiplies_the_count_by_the_dimension(self):
        indices = [(0, 1), (1, 1)]
        self.assertEqual(len(tci_form.append_site(indices, 4)), 8)
        self.assertEqual(len(tci_form.prepend_site(indices, 4)), 8)

    def test_table_1_bond_2_is_a_full_extension_of_bond_1(self):
        """Every pivot list of Table 1 is a subset of an extension."""
        lists = tci_form.PivotLists(TABLE_1)
        self.assertEqual(tci_form.append_site(lists.left(1), 2), list(lists.left(2)))

    def test_extending_the_empty_multi_index_enumerates_one_site(self):
        self.assertEqual(tci_form.append_site([()], 3), [(0,), (1,), (2,)])
        self.assertEqual(tci_form.prepend_site([()], 3), [(0,), (1,), (2,)])


class TestNesting(unittest.TestCase):
    """Nesting is prefix closure on the left and suffix closure on the right."""

    def test_table_1_is_fully_nested(self):
        self.assertTrue(tci_form.PivotLists(TABLE_1).is_fully_nested())

    def test_a_row_pivot_whose_prefix_is_absent_breaks_left_nesting(self):
        """The paper names adding (0, 0) to I_2 as a way to break Table 1.

        The added column pivot keeps the bond square and its own suffix is
        present at the next bond, so right nesting still holds.
        """
        lists = _table_1_with(2, row=(0, 0), column=(1, 1, 1))

        self.assertFalse(lists.is_left_nested_at(2))
        self.assertTrue(lists.is_right_nested_at(2))
        self.assertFalse(lists.is_fully_nested())

    def test_a_column_pivot_whose_suffix_is_absent_breaks_right_nesting(self):
        """A column pivot whose suffix is absent from the next bond.

        The paper's example adds (1, 1, 0) to J_3. At that bond both
        extensions of I_1 are already present, leaving no square counterpart,
        so the same breakage is placed at bond 3.
        """
        lists = _table_1_with(3, row=(1, 0, 0), column=(1, 0))

        self.assertFalse(lists.is_right_nested_at(3))
        self.assertTrue(lists.is_left_nested_at(3))
        self.assertFalse(lists.is_fully_nested())

    def test_nesting_is_defined_only_at_internal_bonds(self):
        """The chain of eq. (37) links bonds 1 to n_sites-1 on both sides."""
        lists = tci_form.PivotLists(TABLE_1)
        for bond in (0, lists.n_sites):
            with self.subTest(bond=bond):
                with self.assertRaises(ValueError):
                    lists.is_left_nested_at(bond)
                with self.assertRaises(ValueError):
                    lists.is_right_nested_at(bond)


class TestPivotLists(unittest.TestCase):
    """The container fixes the bond convention and guards its invariants."""

    def test_from_configuration_is_rank_one_and_fully_nested(self):
        lists = tci_form.PivotLists.from_configuration([1, 0, 1, 1])

        self.assertEqual(lists.n_sites, 4)
        self.assertEqual(lists.ranks, [1, 1, 1, 1, 1])
        self.assertTrue(lists.is_fully_nested())

    def test_halves_of_an_internal_bond_tile_the_sites(self):
        lists = tci_form.PivotLists.from_configuration([1, 0, 1, 1])
        for bond in range(1, lists.n_sites):
            with self.subTest(bond=bond):
                self.assertEqual(
                    lists.left(bond)[0] + lists.right(bond)[0], (1, 0, 1, 1)
                )

    def test_ranks_report_the_bond_dimensions(self):
        self.assertEqual(tci_form.PivotLists(TABLE_1).ranks, [1, 1, 2, 2, 1, 1])

    def test_outer_bonds_are_the_empty_dummy(self):
        lists = tci_form.PivotLists(TABLE_1)
        self.assertEqual(lists.left(0), ((),))
        self.assertEqual(lists.right(lists.n_sites), ((),))

    def test_the_undefined_halves_of_the_outer_bonds_raise(self):
        """right(0) and left(n_sites) name no pivots, so asking for them fails."""
        lists = tci_form.PivotLists(TABLE_1)
        with self.assertRaises(ValueError):
            lists.right(0)
        with self.assertRaises(ValueError):
            lists.left(lists.n_sites)

    def test_negative_bonds_raise_rather_than_wrap(self):
        lists = tci_form.PivotLists(TABLE_1)
        with self.assertRaises(ValueError):
            lists.left(-1)
        with self.assertRaises(ValueError):
            lists.right(-1)

    def test_returned_pivots_cannot_modify_the_stored_ones(self):
        lists = tci_form.PivotLists(TABLE_1)
        with self.assertRaises(AttributeError):
            lists.left(2).append((0, 0))

    def test_replace_installs_new_pivots(self):
        lists = tci_form.PivotLists(TABLE_1)
        lists.replace(2, [(1, 1)], [(0, 0, 1)])

        self.assertEqual(lists.left(2), ((1, 1),))
        self.assertEqual(lists.right(2), ((0, 0, 1),))
        self.assertEqual(lists.ranks, [1, 1, 1, 2, 1, 1])

    def test_replace_normalizes_numpy_integers(self):
        lists = tci_form.PivotLists(TABLE_1)
        lists.replace(2, [np.array([1, 1])], [np.array([0, 0, 1])])
        for index in lists.left(2)[0] + lists.right(2)[0]:
            self.assertNotIsInstance(index, np.integer)

    def test_a_rejected_replace_leaves_the_pivots_unchanged(self):
        lists = tci_form.PivotLists(TABLE_1)
        before = (lists.left(2), lists.right(2))

        for left, right in [
            ([(1, 1)], []),  # empty column side
            ([(1, 1), (1, 0)], [(0, 0, 1)]),  # not square
            ([(1,)], [(0, 0, 1)]),  # row pivot spans the wrong sites
            ([(1, 0), (1, 0)], [(0, 0, 1), (1, 0, 1)]),  # repeated row pivot
            ([(1, 0), (1, 1)], [(0, 0, 1), (0, 0, 1)]),  # repeated column pivot
            ([(1, -1)], [(0, 0, 1)]),  # negative index
        ]:
            with self.subTest(left=left, right=right):
                with self.assertRaises(ValueError):
                    lists.replace(2, left, right)
                self.assertEqual((lists.left(2), lists.right(2)), before)

    def test_non_integer_indices_are_refused(self):
        """A float is refused rather than truncated to the integer below it."""
        lists = tci_form.PivotLists(TABLE_1)
        with self.assertRaises(TypeError):
            lists.replace(2, [(1, 1.0)], [(0, 0, 1)])
        with self.assertRaises(TypeError):
            tci_form.PivotLists.from_configuration([0, 2.9999, 1])

    def test_replace_rejects_an_outer_bond(self):
        lists = tci_form.PivotLists(TABLE_1)
        for bond in (0, lists.n_sites):
            with self.subTest(bond=bond):
                with self.assertRaises(ValueError):
                    lists.replace(bond, [()], [()])

    def test_construction_applies_the_same_checks(self):
        bonds = [(list(left), list(right)) for left, right in TABLE_1]
        bonds[1] = ([(1, 0), (1, 1), (0, 0)], bonds[1][1])
        with self.assertRaises(ValueError):
            tci_form.PivotLists(bonds)

    def test_a_one_site_train_has_no_internal_bonds(self):
        lists = tci_form.PivotLists.from_configuration([3])
        self.assertEqual(lists.n_sites, 1)
        self.assertEqual(lists.ranks, [1, 1])
        self.assertTrue(lists.is_fully_nested())

    def test_rejects_an_empty_configuration(self):
        with self.assertRaises(ValueError):
            tci_form.PivotLists.from_configuration([])


class TestTensorCI(unittest.TestCase):
    """The pivots must index a tensor train over the given dims."""

    def test_rejects_dims_of_the_wrong_length(self):
        box = dense_box(np.ones(TABLE_1_DIMS))
        with self.assertRaises(ValueError):
            tci_form.TensorCI(box, TABLE_1_DIMS[:-1], tci_form.PivotLists(TABLE_1))

    def test_rejects_a_single_site(self):
        box = dense_box(np.ones(3))
        with self.assertRaises(ValueError):
            tci_form.TensorCI(box, (3,), tci_form.PivotLists.from_configuration([0]))

    def test_rejects_dimensions_that_are_not_integers(self):
        pivots = tci_form.PivotLists.from_configuration([0, 0, 0])
        with self.assertRaises(TypeError):
            tci_form.TensorCI(dense_box(np.ones((3, 3, 3))), (3.0, 3.0, 3.0), pivots)

    def test_rejects_pivots_outside_the_dims(self):
        box = dense_box(np.ones((3, 3, 3)))
        for configuration in ([0, 3, 1], [0, 0, 5]):
            with self.subTest(configuration=configuration):
                pivots = tci_form.PivotLists.from_configuration(configuration)
                with self.assertRaises(ValueError):
                    tci_form.TensorCI(box, (3, 3, 3), pivots)

    def test_the_train_follows_updates_to_the_pivots(self):
        dims = (2, 3, 2, 2)
        tensor = np.random.default_rng(0).standard_normal(dims)
        pivots = tci_form.PivotLists.from_configuration([1, 0, 1, 1])
        tensor_ci = tci_form.TensorCI(dense_box(tensor), dims, pivots)

        sweeps.two_site_update(tensor_ci, 2)

        self.assertEqual(tensor_ci.to_tensor_train().bonds, [1, 1, 2, 1, 1])

    def test_repr_reports_the_ranks(self):
        tensor_ci = tci_form.TensorCI(
            dense_box(np.ones(TABLE_1_DIMS)),
            TABLE_1_DIMS,
            tci_form.PivotLists(TABLE_1),
        )
        self.assertIn("ranks=[1, 1, 2, 2, 1, 1]", repr(tensor_ci))


class TestToTensorTrain(unittest.TestCase):
    """The train is the TCI form contracted over its pivots."""

    def test_cores_follow_the_ranks_and_dims(self):
        tensor = np.random.default_rng(1).standard_normal(TABLE_1_DIMS)
        tensor_ci = tci_form.TensorCI(
            dense_box(tensor), TABLE_1_DIMS, tci_form.PivotLists(TABLE_1)
        )

        train = tensor_ci.to_tensor_train()

        self.assertEqual(train.bonds, [1, 1, 2, 2, 1, 1])
        self.assertEqual(train.row_modes, list(TABLE_1_DIMS))

    def test_exact_on_every_slice_when_fully_nested(self):
        """Eq. (38) of the paper, on the fully nested pivots of its Table 1."""
        rng = np.random.default_rng(2)
        real = rng.standard_normal(TABLE_1_DIMS)
        tensors = {
            "real": real,
            "complex": real + 1j * rng.standard_normal(TABLE_1_DIMS),
        }
        pivots = tci_form.PivotLists(TABLE_1)
        configurations = _slice_configurations(pivots, TABLE_1_DIMS)

        for name, tensor in tensors.items():
            with self.subTest(dtype=name):
                tensor_ci = tci_form.TensorCI(dense_box(tensor), TABLE_1_DIMS, pivots)
                full = tensor_ci.to_tensor_train().get_full_tensor()
                npt.assert_allclose(
                    [full[index] for index in configurations],
                    [tensor[index] for index in configurations],
                    rtol=RTOL,
                    atol=ATOL,
                )

    def test_integer_values_give_floating_point_cores(self):
        box = black_box.BlackBox(lambda indices: sum(indices) + 1)
        pivots = tci_form.PivotLists.from_configuration([1, 1, 1])
        tensor_ci = tci_form.TensorCI(box, (3, 3, 3), pivots)
        for core in tensor_ci.to_tensor_train().cores:
            self.assertEqual(core.dtype, np.float64)

    def test_a_singular_pivot_matrix_raises(self):
        tensor_ci = tci_form.TensorCI(
            dense_box(np.zeros(TABLE_1_DIMS)),
            TABLE_1_DIMS,
            tci_form.PivotLists(TABLE_1),
        )
        with self.assertRaises(np.linalg.LinAlgError):
            tensor_ci.to_tensor_train()


def _complex_train() -> tensor_train.TensorTrain:
    """exp(i s) + exp(2i s) for s = x1 + ... + x4 on eight nodes per site."""
    nodes = np.linspace(-1.0, 1.0, 8)
    total = sum(np.ix_(*[nodes] * 4))
    return tensor_train.tt_svd(np.exp(1j * total) + np.exp(2j * total), error=0)


class TestFromTensorTrain(unittest.TestCase):
    """CI-canonicalization brings a tensor train into TCI form from its cores."""

    def test_round_trips_a_train_with_fully_nested_pivots(self):
        single = tensor_train.rand([2, 3, 2, 3, 2, 3], ranks=3, seed=1)
        for name, train in {
            "random": tensor_train.rand([3, 4, 3, 4, 3], ranks=4, seed=7),
            "doubled": single + single,
            "quantics": tensor_train.rand([2] * 8, ranks=5, seed=3),
            "complex": _complex_train(),
        }.items():
            with self.subTest(train=name):
                tensor_ci = tci_form.TensorCI.from_tensor_train(train)

                self.assertTrue(tensor_ci.pivots.is_fully_nested())
                npt.assert_allclose(
                    tensor_ci.to_tensor_train().get_full_tensor(),
                    train.get_full_tensor(),
                    rtol=RTOL,
                    atol=ATOL,
                )

    def test_samples_the_train_once_at_its_largest_entry(self):
        """The largest entry of the rational tensor, F(0, 0, 0, 0, 0) = 1."""
        full = dense(rational, RATIONAL_DIMS)
        train = tensor_train.tt_svd(full, error=1e-12)

        tensor_ci = tci_form.TensorCI.from_tensor_train(train)

        self.assertEqual(tensor_ci.box.n_evals, 1)
        self.assertAlmostEqual(tensor_ci.box.max_modulus, np.abs(full).max(), 12)

    def test_holds_the_rank_of_the_tensor_at_each_bond(self):
        """Adding a train to itself doubles its bond dimensions, not its ranks."""
        train = tensor_train.rand([2, 3, 2, 3, 2, 3], ranks=3, seed=1)
        doubled = train + train
        self.assertEqual(doubled.bonds, [1, 6, 6, 6, 6, 6, 1])

        tensor_ci = tci_form.TensorCI.from_tensor_train(doubled)

        self.assertEqual(tensor_ci.pivots.ranks, [1, 2, 3, 3, 3, 3, 1])

    def test_finds_the_ranks_that_tci_finds_by_sampling(self):
        train = tensor_train.rand([3, 4, 3, 4, 3], ranks=4, seed=7)

        canonical = tci_form.TensorCI.from_tensor_train(train)
        sampled = tci.tci(
            black_box.tt_as_black_box(train), (3, 4, 3, 4, 3), [[0] * 5], 1e-12
        )

        self.assertEqual(canonical.pivots.ranks, sampled.pivots.ranks)

    def test_a_train_from_tt_svd_recompresses_like_an_interpolation(self):
        """The ranks match a recompression of the tci result in test_sweeps."""
        train = tensor_train.tt_svd(dense(rational, RATIONAL_DIMS), error=1e-12)
        tensor_ci = tci_form.TensorCI.from_tensor_train(train)

        sweeps.recompress(tensor_ci, 1e-4)

        self.assertEqual(tensor_ci.pivots.ranks, [1, 5, 5, 5, 5, 1])
        self.assertTrue(tensor_ci.pivots.is_fully_nested())

    def test_rejects_a_zero_train(self):
        """A zero last core leaves every partial product before it nonzero."""
        zero_last = tensor_train.rand([2, 3, 2], ranks=2, seed=0)
        zero_last.cores[-1] = np.zeros_like(zero_last.cores[-1])
        for name, train in {
            "zero cores": tensor_train.zeros([2, 3, 2]),
            "zero last core": zero_last,
        }.items():
            with self.subTest(train=name):
                with self.assertRaises(ValueError):
                    tci_form.TensorCI.from_tensor_train(train)

    def test_rejects_a_tensor_train_matrix(self):
        train = tensor_train.rand([(2, 2)] * 3, ranks=2, seed=0)
        with self.assertRaises(tensor_train.WrongTTType):
            tci_form.TensorCI.from_tensor_train(train)


def _signed_train(seed: int) -> tensor_train.TensorTrain:
    """A random train with entries of both signs."""
    return tensor_train.rand([3, 4, 2, 5], ranks=3, seed=seed) - tensor_train.rand(
        [3, 4, 2, 5], ranks=2, seed=seed + 100
    )


class TestFindMaxAbs(unittest.TestCase):
    """``find_max_abs`` returns an entry, never above the largest modulus."""

    def test_the_entry_is_at_its_index_and_bounded_by_the_largest(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                train = _signed_train(seed)

                value, index = tci_form.find_max_abs(train)

                npt.assert_allclose(value, train.get_element(index), rtol=RTOL)
                self.assertLessEqual(
                    abs(value), np.abs(train.matricize()).max() * (1 + RTOL)
                )

    def test_finds_the_largest_modulus_of_these_trains(self):
        """On these trains the crosses hold an entry of largest modulus."""
        grid = (np.arange(64) + 0.5) / 64
        field = np.outer(np.sin(3 * np.pi * grid), np.cos(2 * np.pi * grid))
        bits = (np.arange(1024) + 0.5) / 1024
        cases = {
            "two cores": tensor_train.tt_svd(field, error=1e-12),
            "QTT": tensor_train.tt_svd(
                (np.exp(-((bits - 0.3) ** 2) / 0.01) - 0.5).reshape([2] * 10),
                error=1e-12,
            ),
            "random": _signed_train(7),
        }
        for name, train in cases.items():
            with self.subTest(name):
                value, _ = tci_form.find_max_abs(train)

                npt.assert_allclose(
                    abs(value), np.abs(train.matricize()).max(), rtol=RTOL
                )

    def test_never_below_the_entry_from_tensor_train_samples(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                train = tensor_train.rand([4] * 8, ranks=6, seed=seed) - (
                    tensor_train.rand([4] * 8, ranks=5, seed=seed + 1000)
                )
                sampled = tci_form.TensorCI.from_tensor_train(train).box.max_modulus

                value, _ = tci_form.find_max_abs(train)

                self.assertGreaterEqual(abs(value), sampled)

    def test_complex_train(self):
        real, imag = _signed_train(20), _signed_train(21)
        train = tensor_train.TensorTrain(
            [r + 1j * i for r, i in zip(real.cores, imag.cores)]
        )

        value, index = tci_form.find_max_abs(train)

        self.assertIsInstance(value, complex)
        npt.assert_allclose(value, train.get_element(index), rtol=RTOL)
        self.assertLessEqual(abs(value), np.abs(train.matricize()).max() * (1 + RTOL))

    def test_zero_train_gives_the_first_entry(self):
        value, index = tci_form.find_max_abs(tensor_train.zeros([2, 3, 2]))

        self.assertEqual((value, index), (0.0, [0, 0, 0]))

    def test_rejects_a_tensor_train_matrix(self):
        train = tensor_train.rand([(2, 2)] * 3, ranks=2, seed=0)
        with self.assertRaises(tensor_train.WrongTTType):
            tci_form.find_max_abs(train)


if __name__ == "__main__":
    unittest.main()
