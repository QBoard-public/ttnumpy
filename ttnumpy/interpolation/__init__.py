# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Interpolation of black-box functions and tensors into tensor trains.

Tensor cross interpolation builds a tensor train from a small number of
sampled entries, in contrast to the SVD-based constructors in
:mod:`ttnumpy.tensor_train`, which consume the whole tensor.

Modules, from the drivers down:

- ``tci``: :func:`~ttnumpy.tci` and :func:`~ttnumpy.add_global_pivots` run
  half-sweeps of 2-site updates. :func:`~ttnumpy.elementwise` runs
  :func:`~ttnumpy.tci` on a function of tensor trains.
  :func:`~ttnumpy.find_pivots` searches for configurations to start from or
  to add.
- ``sweeps``: the 2-site, 1-site and 0-site updates of one bond and their
  sweeps.
- ``prrlu``: the factorization that selects the pivots of an update.
- ``tci_form``: the pivot lists and the TCI form, which turns them into a
  tensor train.
- ``black_box``: the sampler, which evaluates each configuration once and
  caches it.

A call of :func:`~ttnumpy.tci` runs ``tci._two_site_sweep``, which calls
``sweeps.two_site_update`` at every bond. The update samples a slice through
``black_box.BlackBox.sample`` and factorizes it with ``prrlu.prrlu`` or
``prrlu.rook_prrlu``.
"""
