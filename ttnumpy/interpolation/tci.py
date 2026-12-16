# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The tensor cross interpolation drivers, built on 2-site updates.

:func:`~ttnumpy.tci` builds a TCI form from given configurations.
:func:`~ttnumpy.add_global_pivots` adds configurations to an existing one.
Both then alternate forward and backward half-sweeps of 2-site updates from
:mod:`ttnumpy.interpolation.sweeps`, each updating every bond once, until the
ranks stop growing with every pivot error within ``error_threshold``.
:func:`~ttnumpy.find_pivots` searches for configurations to give to either
of them. :func:`~ttnumpy.elementwise` runs :func:`~ttnumpy.tci` on a function
of tensor trains, sampled through their cores.

Cost, for ``n`` sites of dimension ``d`` and largest rank ``chi``:

- Half-sweep: ``O(n chi^2 d^2)`` requests to the sampler and
  ``O(n chi^2 d^2 (chi + n))`` time.
- Half-sweep with rook search: ``O(n s chi d)`` requests and
  ``O(n s chi d (chi + n))`` time, for ``s`` rows and columns read per slice.
- The sampler caches every distinct value it evaluates, each keyed by its
  ``n`` indices. Requests repeated across half-sweeps are served from the
  cache.
- Pivot lists: ``O(n^2 chi)`` integers.
- Contraction into a tensor train: ``O(n chi^2 d)`` requests and
  ``O(n d chi^3)`` time.
- Adding ``p`` configurations: ``O(n (chi + p)^2)`` requests, of which
  ``O(n (chi + p) p)`` are for values not yet sampled, and
  ``O(n (chi + p)^3)`` time, before the half-sweeps.

Overall, a run of ``h`` half-sweeps takes ``O(h n chi^2 d^2 (chi + n))`` time
plus ``e`` calls to the function, one per distinct configuration sampled,
with ``e = O(h n chi^2 d^2)``, and ``O(e n + n^2 chi + chi^2 d^2)`` memory.

Reference:
    Y. Núñez Fernández et al., Learning tensor networks with tensor cross
    interpolation: new algorithms and libraries, SciPost Phys. 18, 104
    (2025), Secs. 4.3.1 and 4.3.5.
"""

import logging
import operator
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from ttnumpy import tensor_train
from ttnumpy.interpolation import tci_form
from ttnumpy.interpolation.black_box import (
    BlackBox,
    BlackBoxFunction,
    _prefix_products,
)
from ttnumpy.interpolation.sweeps import (
    PivotSearch,
    _check_pivot_search,
    _check_threshold,
    _insert_pivots,
    _sampled_scale,
    two_site_update,
)
from ttnumpy.logger_config import PACKAGE_LOGGER_NAME

logger = logging.getLogger(PACKAGE_LOGGER_NAME)


@dataclass(frozen=True)
class TCIInfo:
    """Progress and outcome of a run of :func:`tci` or :func:`add_global_pivots`."""

    #: Number of half-sweeps performed.
    num_half_sweeps_run: int
    #: Whether the last half-sweep kept every pivot error within the threshold
    #: without raising a rank or the largest sampled modulus.
    converged: bool
    #: Largest pivot error of each half-sweep, relative to the largest modulus
    #: sampled before that half-sweep.
    pivot_errors: Tuple[float, ...]
    #: Largest rank after each half-sweep.
    max_ranks: Tuple[int, ...]


def _check_run(
    error_threshold: float,
    max_rank: Optional[int],
    max_half_sweeps: int,
    pivot_search: str,
) -> None:
    """Reject settings that no run of half-sweeps can use, before it samples."""
    _check_threshold(error_threshold, max_rank)
    if max_half_sweeps < 1:
        raise ValueError(f"max_half_sweeps must be positive; got {max_half_sweeps}.")
    _check_pivot_search(pivot_search)


def _checked_dims(dims: Sequence[int], name: str) -> Tuple[int, ...]:
    """``dims`` as a tuple of ints: two or more sites, each of dimension 2 or more."""
    dims = tuple(map(operator.index, dims))
    if len(dims) < 2 or any(dim < 2 for dim in dims):
        raise ValueError(
            f"{name} needs at least two sites, each of dimension at least 2; "
            f"got dims {dims}."
        )
    return dims


def _configurations(
    configurations: Sequence[Sequence[int]], dims: Sequence[int], name: str
) -> List[tci_form.MultiIndex]:
    """``configurations`` as tuples of ints: one or more, each inside ``dims``."""
    checked = []
    for configuration in configurations:
        if not hasattr(configuration, "__len__"):
            raise TypeError(
                f"{name} must hold configurations, each a sequence of indices; "
                f"got {configuration!r}."
            )
        checked.append(tuple(map(operator.index, configuration)))
    if not checked:
        raise ValueError(f"{name} must hold at least one configuration.")
    for configuration in checked:
        if len(configuration) != len(dims):
            raise ValueError(
                f"{name} must give one index per site; got {configuration} for "
                f"{len(dims)} sites."
            )
        if any(not 0 <= index < dim for index, dim in zip(configuration, dims)):
            raise ValueError(f"{name} holds {configuration}, outside dims {dims}.")
    return checked


def _two_site_sweep(
    tensor_ci: tci_form.TensorCI,
    error_threshold: float,
    max_rank: Optional[int],
    max_half_sweeps: int,
    pivot_search: PivotSearch,
    seed: Optional[int],
    name: str,
) -> TCIInfo:
    """Alternate 2-site half-sweeps, forward first, until the form converges.

    Each half-sweep is logged at DEBUG and the outcome at INFO to the
    ``ttnumpy`` logger under ``name``, and a run that reaches
    ``max_half_sweeps`` unconverged as a warning.
    """
    bonds = range(1, len(tensor_ci.dims))
    rng = np.random.default_rng(seed)
    num_half_sweeps_run = 0
    pivot_errors: List[float] = []
    max_ranks: List[int] = []
    converged = False
    while not converged and num_half_sweeps_run < max_half_sweeps:
        scale = tensor_ci.box.max_modulus
        ranks_before = tensor_ci.pivots.ranks
        pivot_error = 0.0
        for bond in bonds if num_half_sweeps_run % 2 == 0 else reversed(bonds):
            update = two_site_update(
                tensor_ci, bond, error_threshold * scale, max_rank, pivot_search, rng
            )
            pivot_error = max(pivot_error, update.pivot_error / scale)
        pivot_errors.append(pivot_error)
        max_ranks.append(max(tensor_ci.pivots.ranks))
        num_half_sweeps_run += 1
        # without max_rank prrLU stops at the threshold, so the pivot error is
        # within it in every half-sweep. A grown rank marks a slice that needed
        # more pivots than its bond held. Pivots also change at equal ranks,
        # and a fallen rank drops pivots the threshold does not need.
        # A larger modulus raises the threshold of the next half-sweep, which
        # can then drop pivots this one kept.
        converged = (
            pivot_error <= error_threshold
            and all(
                after <= before
                for after, before in zip(tensor_ci.pivots.ranks, ranks_before)
            )
            and tensor_ci.box.max_modulus == scale
        )
        logger.debug(
            "%s half-sweep %d/%d: ranks %s, relative pivot error %.2e, "
            "%d evaluations",
            name,
            num_half_sweeps_run,
            max_half_sweeps,
            tensor_ci.pivots.ranks,
            pivot_error,
            tensor_ci.box.n_evals,
        )

    logger.info(
        "%s stopped after %d half-sweep(s) (%s): ranks %s, relative pivot "
        "error %.2e, %d evaluations",
        name,
        num_half_sweeps_run,
        "converged" if converged else "max_half_sweeps",
        tensor_ci.pivots.ranks,
        pivot_error,
        tensor_ci.box.n_evals,
    )
    if not converged:
        logger.warning(
            "%s did not converge in %d half-sweep(s): relative pivot error "
            "%.2e against error_threshold %.2e",
            name,
            num_half_sweeps_run,
            pivot_error,
            error_threshold,
        )
    return TCIInfo(
        num_half_sweeps_run, converged, tuple(pivot_errors), tuple(max_ranks)
    )


def tci(
    element_function: Union[BlackBoxFunction, BlackBox],
    dims: Sequence[int],
    initial_pivots: Sequence[Sequence[int]],
    error_threshold: float = 1e-7,
    max_rank: Optional[int] = None,
    max_half_sweeps: int = 20,
    return_info: bool = False,
    pivot_search: PivotSearch = "full",
    seed: Optional[int] = None,
) -> Union[tci_form.TensorCI, Tuple[tci_form.TensorCI, TCIInfo]]:
    """Interpolate a tensor by two-site tensor cross interpolation.

    Starts from the first initial pivot, adds the others as global pivots, and
    alternates forward and backward half-sweeps, each updating every bond once.
    An update samples the tensor on the slice through its bond, with the two
    sites at the bond free and the others pinned to neighbouring pivots, and
    its pivot error is the largest deviation of the train from the tensor on
    that slice. Each half-sweep refuses pivots at or below ``error_threshold``
    times the largest modulus sampled before it. The run stops once a
    half-sweep keeps every pivot error within that threshold without raising a
    rank or the largest sampled modulus. A run that reaches ``max_half_sweeps``
    first is logged as a warning to the ``ttnumpy`` logger.

    Only the slices are sampled, and the pivot errors cover no entry outside
    them: a feature that no slice reaches, such as an isolated spike, is
    absent from the result without affecting the pivot errors.

    Args:
        element_function: Tensor element at a configuration, called with a
            tuple of Python ints, one index per site. Either a plain function
            or a :class:`BlackBox`; a BlackBox is used as it is, so its cache
            and counters carry over, and a function is wrapped in a new one.
        dims: One dimension per site.
        initial_pivots: Configurations the first pivots are taken from, each
            with one index per site. The tensor must be nonzero at one or more
            of them.
        error_threshold: Threshold on the pivot error, relative to the largest
            modulus sampled before each half-sweep.
        max_rank: Upper bound on the number of pivots at each bond.
        max_half_sweeps: Largest number of half-sweeps to run.
        return_info: If True, also return a :class:`TCIInfo` with the pivot
            error and largest rank of every half-sweep.
        pivot_search: ``"full"`` samples every slice whole. ``"rook"``
            samples whole rows and columns of a slice as a rook search
            reaches them, so its pivot errors cover only those (see
            :func:`~ttnumpy.interpolation.sweeps.two_site_update`).
        seed: Seed of the random columns of the rook search, for
            reproducible results.

    Raises:
        TypeError: If an initial pivot is not a sequence, or dims or an initial
            pivot has an entry that is not an integer.
        ValueError: If error_threshold is negative or NaN, max_rank or
            max_half_sweeps is not positive, pivot_search is neither
            ``"full"`` nor ``"rook"``, dims has fewer than two sites or a
            dimension below 2, initial_pivots is empty, an initial pivot
            does not give one index per site or lies outside dims, the tensor
            vanishes at every initial pivot, or element_function returns a
            value that is not finite.

    Returns:
        TensorCI: The interpolation, or a tuple (TensorCI, TCIInfo) if
        return_info is True. It holds the sampler with every value sampled,
        and its :meth:`~ttnumpy.TensorCI.to_tensor_train`
        builds a :class:`~ttnumpy.tensor_train.TensorTrain` through the same
        cache.

    Reference:
        Y. Núñez Fernández et al., Learning tensor networks with tensor cross
        interpolation: new algorithms and libraries, SciPost Phys. 18, 104
        (2025), Secs. 4.3.1 and 4.3.5.
    """
    _check_run(error_threshold, max_rank, max_half_sweeps, pivot_search)
    dims = _checked_dims(dims, "tci")
    configurations = _configurations(initial_pivots, dims, "initial_pivots")
    box = (
        element_function
        if isinstance(element_function, BlackBox)
        else BlackBox(element_function)
    )
    values = box.evaluate(configurations)
    if not values.any():
        raise ValueError("the tensor vanishes at every initial pivot.")
    tensor_ci = tci_form.TensorCI(
        box, dims, tci_form.PivotLists.from_configuration(configurations[0])
    )
    if len(configurations) > 1:
        _insert_pivots(
            tensor_ci, configurations, error_threshold * box.max_modulus, max_rank
        )
    info = _two_site_sweep(
        tensor_ci,
        error_threshold,
        max_rank,
        max_half_sweeps,
        pivot_search,
        seed,
        "tci",
    )
    if return_info:
        return tensor_ci, info
    return tensor_ci


def add_global_pivots(
    tensor_ci: tci_form.TensorCI,
    configurations: Sequence[Sequence[int]],
    error_threshold: float = 1e-7,
    max_rank: Optional[int] = None,
    max_half_sweeps: int = 20,
    return_info: bool = False,
    pivot_search: PivotSearch = "full",
    seed: Optional[int] = None,
) -> Union[tci_form.TensorCI, Tuple[tci_form.TensorCI, TCIInfo]]:
    """Add global pivots to a TCI form and sweep it until it converges, in place.

    Each configuration is split at every bond, and its halves join the pivots
    there as candidates of a 0-site update. The form is then swept by 2-site
    updates as in :func:`tci`. A configuration whose halves no factorization
    selects leaves no pivot.

    Args:
        tensor_ci: Tensor in TCI form to extend.
        configurations: Global pivots, each with one index per site.
        error_threshold: Threshold on the pivot error, relative to the largest
            modulus sampled, which includes the values at the configurations.
        max_rank, max_half_sweeps, return_info, pivot_search, seed: As for
            :func:`tci`.

    Raises:
        TypeError: If a configuration is not a sequence or has an entry that is
            not an integer.
        ValueError: If error_threshold is negative or NaN, max_rank or
            max_half_sweeps is not positive, pivot_search is neither
            ``"full"`` nor ``"rook"``, configurations is empty, a
            configuration does not give one index per site or lies outside
            the dims of tensor_ci, no nonzero value has been sampled, or the
            sampled function returns a value that is not finite.

    Returns:
        TensorCI: ``tensor_ci``, or a tuple (TensorCI, TCIInfo) if return_info
        is True.

    Reference:
        Y. Núñez Fernández et al., Learning tensor networks with tensor cross
        interpolation: new algorithms and libraries, SciPost Phys. 18, 104
        (2025), Sec. 4.3.5.
    """
    _check_run(error_threshold, max_rank, max_half_sweeps, pivot_search)
    proposals = _configurations(configurations, tensor_ci.dims, "configurations")
    tensor_ci.box.evaluate(proposals)
    scale = _sampled_scale(tensor_ci)
    _insert_pivots(tensor_ci, proposals, error_threshold * scale, max_rank)
    info = _two_site_sweep(
        tensor_ci,
        error_threshold,
        max_rank,
        max_half_sweeps,
        pivot_search,
        seed,
        "add_global_pivots",
    )
    if return_info:
        return tensor_ci, info
    return tensor_ci


def elementwise(
    function: Callable[..., np.ndarray],
    trains: Sequence[tensor_train.TensorTrain],
    error_threshold: float = 1e-7,
    max_rank: Optional[int] = None,
    max_half_sweeps: int = 20,
    return_info: bool = False,
    pivot_search: PivotSearch = "full",
    seed: Optional[int] = None,
) -> Union[tensor_train.TensorTrain, Tuple[tensor_train.TensorTrain, TCIInfo]]:
    """Interpolate a function of tensor trains, entry by entry, by :func:`tci`.

    The result approximates ``function(x_1[i], ..., x_N[i])`` at every
    configuration ``i`` of the trains ``x_1 .. x_N``. ``function`` is called
    as a NumPy ufunc is, with one array per train holding the values of that
    train at a batch of configurations. It returns one value per
    configuration. The values of each train are contracted from its cores, one
    batch per request.

    The run starts from the pivots at the middle bond of each train in the
    form of :meth:`~ttnumpy.TensorCI.from_tensor_train`. A train whose tensor
    is zero adds no start. Without any, the run starts from the all-zero
    configuration.

    Args:
        function: Function of ``len(trains)`` arrays of equal length,
            returning an array of that length.
        trains: Tensor trains in TT format with equal dimensions, one per
            argument of ``function``.
        error_threshold, max_rank, max_half_sweeps: As for :func:`tci`.
        return_info, pivot_search, seed: As for :func:`tci`.

    Raises:
        WrongTTType: If a train is in tensor train matrix format.
        ValueError: If trains is empty, the trains differ in their
            dimensions, an argument fails the checks of :func:`tci`,
            ``function`` returns an array of another shape or a value that is
            not finite, or ``function`` vanishes at every start.

    Returns:
        TensorTrain: The interpolation, or a tuple (TensorTrain, TCIInfo) if
        return_info is True.
    """
    if not trains:
        raise ValueError("elementwise needs at least one tensor train.")
    cores = [[core[:, :, 0, :] for core in train.cores] for train in trains]
    dims = _checked_dims([core.shape[1] for core in cores[0]], "elementwise")
    if any([core.shape[1] for core in train] != list(dims) for train in cores):
        raise ValueError(
            "elementwise needs tensor trains of equal dimensions; got "
            f"{[[core.shape[1] for core in train] for train in cores]}."
        )

    starts = []
    for train in trains:
        try:
            pivots = tci_form.TensorCI.from_tensor_train(train).pivots
        except ValueError:
            # raised only for a train whose tensor is zero
            continue
        # one bond gives rank-many configurations per train. Every bond gives
        # about n_sites times as many, each offered to every bond as a global
        # pivot
        bond = len(dims) // 2
        starts += [
            left + right for left, right in zip(pivots.left(bond), pivots.right(bond))
        ]
    initial = list(dict.fromkeys(starts)) or [(0,) * len(dims)]

    box = BlackBox(
        lambda configurations: function(
            *[_prefix_products(train, configurations)[:, 0] for train in cores]
        ),
        batched=True,
    )
    tensor_ci, info = tci(
        box,
        dims,
        initial,
        error_threshold=error_threshold,
        max_rank=max_rank,
        max_half_sweeps=max_half_sweeps,
        return_info=True,
        pivot_search=pivot_search,
        seed=seed,
    )
    train = tensor_ci.to_tensor_train()
    if return_info:
        return train, info
    return train


def _climb(
    score: Callable[[List[tci_form.MultiIndex]], np.ndarray],
    dims: Tuple[int, ...],
    start: tci_form.MultiIndex,
    start_score: float,
) -> Tuple[tci_form.MultiIndex, float]:
    """Coordinate ascent of ``score`` from ``start``, one site at a time.

    Returns:
        tuple: The configuration where a pass over the sites moved nothing,
        and its score.
    """
    current, best = start, start_score
    moved = True
    while moved:
        moved = False
        for site, dim in enumerate(dims):
            candidates = [
                current[:site] + (value,) + current[site + 1 :] for value in range(dim)
            ]
            scores = score(candidates)
            top = int(np.argmax(scores))
            if scores[top] > best:
                current, best, moved = candidates[top], float(scores[top]), True
    return current, best


def find_pivots(
    element_function: Union[BlackBoxFunction, BlackBox],
    dims: Sequence[int],
    tensor_ci: Optional[tci_form.TensorCI] = None,
    error_threshold: float = 1e-7,
    n_samples: int = 2000,
    n_climbs: int = 5,
    seed: Optional[int] = None,
) -> Tuple[List[float], List[List[int]]]:
    """Search for configurations where ``|F|`` or the error of a TCI form is large.

    Without ``tensor_ci`` the score of a configuration is ``|F|`` there, and
    the configurations found serve as the ``initial_pivots`` of :func:`tci`.
    With ``tensor_ci`` the score is ``|F - F~|``, where ``F~`` is the train of
    ``tensor_ci``, and they serve as the configurations of
    :func:`add_global_pivots`.

    The search scores ``n_samples`` configurations drawn uniformly at random
    and climbs from the ``n_climbs`` distinct ones with the highest scores, or
    from every distinct one if there are fewer. A climb
    visits the sites in order. At each site it scores every value with the
    other sites fixed and moves to the best one if that scores higher. It
    stops after a pass over the sites that moves nothing, at a local maximum
    of the score. Where the score is constant over a region, a climb stops
    at whichever point of it it reaches first.

    The function is called once per distinct configuration scored:
    ``n_samples`` times at most, plus ``sum(dims)`` times at most per pass of
    each climb. With ``tensor_ci``, its train is contracted once, which
    samples ``tensor_ci.box`` as :meth:`~ttnumpy.TensorCI.to_tensor_train`
    does, and evaluated at each configuration scored in ``O(n chi^2)`` time
    for ``n`` sites and largest rank ``chi``.

    Args:
        element_function: Tensor element at a configuration, as in
            :func:`tci`. A :class:`BlackBox` is used as it is, so passing the
            box of ``tensor_ci``, or a box later given to :func:`tci`, shares
            its cache and counters.
        dims: One dimension per site, equal to ``tensor_ci.dims`` if
            ``tensor_ci`` is given.
        tensor_ci: TCI form whose error is searched. Its pivots are not
            changed.
        error_threshold: A configuration is returned only if its score
            exceeds this times the largest modulus sampled, by the search and,
            with ``tensor_ci``, by its box.
        n_samples: Number of random configurations scored.
        n_climbs: Number of climbs, each from one of the random
            configurations.
        seed: Seed of the random configurations, for reproducible results.

    Raises:
        TypeError: If dims has an entry that is not an integer.
        ValueError: If dims has fewer than two sites or a dimension below 2,
            dims differs from the dims of tensor_ci, error_threshold is
            negative or NaN, n_samples is not positive, n_climbs is not in
            ``1 .. n_samples``, or element_function returns a value that is
            not finite.

    Returns:
        tuple: The scores and the configurations, one per distinct end point
        of a climb whose score exceeds the threshold, in decreasing order of
        score. Both lists are empty if no end point does.
    """
    _check_threshold(error_threshold, None)
    dims = _checked_dims(dims, "find_pivots")
    if tensor_ci is not None and dims != tensor_ci.dims:
        raise ValueError(
            f"dims must equal the dims of tensor_ci; got {dims} for "
            f"{tensor_ci.dims}."
        )
    if n_samples < 1:
        raise ValueError(f"n_samples must be positive; got {n_samples}.")
    if not 1 <= n_climbs <= n_samples:
        raise ValueError(
            f"n_climbs must be in 1..n_samples = 1..{n_samples}; got {n_climbs}."
        )
    box = (
        element_function
        if isinstance(element_function, BlackBox)
        else BlackBox(element_function)
    )

    if tensor_ci is None:

        def score(configurations: List[tci_form.MultiIndex]) -> np.ndarray:
            return np.abs(box.evaluate(configurations))

    else:
        cores = [core[:, :, 0, :] for core in tensor_ci.to_tensor_train().cores]

        def score(configurations: List[tci_form.MultiIndex]) -> np.ndarray:
            exact = box.evaluate(configurations)
            approximate = _prefix_products(cores, configurations)[:, 0]
            return np.abs(exact - approximate)

    rng = np.random.default_rng(seed)
    # distinct configurations, so that no two climbs start at the same one
    samples = list(
        dict.fromkeys(
            tuple(map(int, row))
            for row in rng.integers(0, dims, size=(n_samples, len(dims)))
        )
    )
    sample_scores = score(samples)
    found = {}
    for index in np.argsort(-sample_scores, kind="stable")[:n_climbs]:
        end, end_score = _climb(
            score, dims, samples[index], float(sample_scores[index])
        )
        found[end] = end_score

    scale = box.max_modulus
    if tensor_ci is not None:
        scale = max(scale, tensor_ci.box.max_modulus)
    kept = sorted(
        (
            (end_score, end)
            for end, end_score in found.items()
            if end_score > error_threshold * scale
        ),
        reverse=True,
    )
    logger.info(
        "find_pivots kept %d of %d end point(s): largest score %.2e, largest "
        "modulus sampled %.2e, %d evaluations",
        len(kept),
        len(found),
        max(found.values()),
        scale,
        box.n_evals,
    )
    return [end_score for end_score, _ in kept], [list(end) for _, end in kept]
