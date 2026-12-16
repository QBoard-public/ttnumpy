# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Sampling wrapper for the function that tensor cross interpolation reads.

Neighbouring bonds share pivots, so a sweep requests the same configuration
several times. The wrapper evaluates each one once and counts the distinct
evaluations.

What is sampled is addressed by indices, not by coordinates. A function of
real arguments reaches TCI through a grid supplied by the caller::

    nodes = np.linspace(-1.0, 1.0, 64)
    box = BlackBox(lambda indices: f(*(nodes[i] for i in indices)))

A function that takes many configurations at once, one per row of an
integer array, is wrapped with ``batched=True``. It is called once per
request, with the configurations of the request not yet evaluated::

    box = BlackBox(lambda configurations: f(*nodes[configurations].T), batched=True)
"""

import cmath
import operator
from typing import Callable, Dict, List, Sequence, Tuple, Union

import numpy as np

from ttnumpy import tensor_train

#: One index per tensor axis, addressing a single element.
Configuration = Sequence[int]

#: Shape of the function TCI samples, which takes one configuration and
#: returns the value there.
BlackBoxFunction = Callable[[Tuple[int, ...]], complex]

#: Shape of a batched function, which takes an integer array of shape
#: ``(m, n_sites)`` with one configuration per row and returns the ``m``
#: values there.
BatchedFunction = Callable[[np.ndarray], np.ndarray]


class BlackBox:
    """A function of discrete indices, memoized and counted.

    The wrapped function is called with a tuple of Python ints, whatever
    sequence type the caller passed. A batched function is called once per
    request of several configurations, with those not yet evaluated.
    """

    def __init__(
        self,
        element_function: Union[BlackBoxFunction, BatchedFunction],
        batched: bool = False,
    ):
        """Wrap a function of indices, called at most once per configuration.

        Args:
            element_function: Returns the tensor element at a configuration
                of indices. With ``batched=True`` it takes an integer array of
                shape ``(m, n_sites)`` with one configuration per row and
                returns the ``m`` elements as an array of shape ``(m,)``.
            batched: Whether ``element_function`` takes many configurations
                at once.
        """
        self._element_function = element_function
        self._batched = batched
        self._cache: Dict[Tuple[int, ...], complex] = {}
        self._n_requests = 0
        self._max_modulus = 0.0

    def __call__(self, indices: Configuration) -> complex:
        """Value of the wrapped function at ``indices``.

        Args:
            indices: One index per axis, as any sequence of integers.

        Raises:
            TypeError: If an index is not an integer.
            ValueError: If the wrapped function returns a value that is not
                finite. The value is not cached.

        Returns:
            complex: The tensor element at ``indices``.
        """
        key = tuple(map(operator.index, indices))
        self._fill([key])
        return self._cache[key]

    def evaluate(self, configurations: Sequence[Configuration]) -> np.ndarray:
        """Values at ``configurations``, one request each.

        Args:
            configurations: One index per axis for each, as any sequences of
                integers.

        Raises:
            TypeError: If an index is not an integer.
            ValueError: If the wrapped function returns a value that is not
                finite, or a batched function returns an array of another
                shape. The values of that call are not cached.

        Returns:
            numpy.ndarray: Array of shape ``(len(configurations),)``.
        """
        keys = [tuple(map(operator.index, indices)) for indices in configurations]
        self._fill(keys)
        return np.array([self._cache[key] for key in keys])

    def sample(
        self, rows: Sequence[Tuple[int, ...]], columns: Sequence[Tuple[int, ...]]
    ) -> np.ndarray:
        """Values at every row multi-index followed by every column multi-index.

        Costs ``len(rows) * len(columns)`` requests.

        Args:
            rows: Multi-indices covering the leading sites.
            columns: Multi-indices covering the trailing sites.

        Raises:
            TypeError: If an index is not an integer.
            ValueError: If the wrapped function returns a value that is not
                finite, or a batched function returns an array of another
                shape.

        Returns:
            numpy.ndarray: Matrix of shape ``(len(rows), len(columns))`` whose
            entry ``[r, c]`` is the value at ``rows[r] + columns[c]``.
        """
        rows = [tuple(map(operator.index, row)) for row in rows]
        columns = [tuple(map(operator.index, column)) for column in columns]
        keys = [row + column for row in rows for column in columns]
        self._fill(keys)
        cache = self._cache
        return np.array([cache[key] for key in keys]).reshape(len(rows), len(columns))

    def _fill(self, keys: List[Tuple[int, ...]]) -> None:
        """Evaluate the keys not in the cache and count every key as a request.

        Raises:
            ValueError: If a value is not finite, or a batched function
                returns an array of another shape. No value of that call is
                cached.
        """
        self._n_requests += len(keys)
        cache = self._cache
        missing = [key for key in dict.fromkeys(keys) if key not in cache]
        if not missing:
            return
        if not self._batched:
            for key in missing:
                value = self._element_function(key)
                if not cmath.isfinite(value):
                    raise _not_finite(value, key)
                cache[key] = value
                self._max_modulus = max(self._max_modulus, float(abs(value)))
            return
        values = np.asarray(self._element_function(np.array(missing, dtype=np.intp)))
        if values.shape != (len(missing),):
            raise ValueError(
                f"element_function returned shape {values.shape} for "
                f"{len(missing)} configurations; expected ({len(missing)},)."
            )
        finite = np.isfinite(values)
        if not finite.all():
            position = int(np.argmin(finite))
            raise _not_finite(values[position], missing[position])
        cache.update(zip(missing, values))
        self._max_modulus = max(self._max_modulus, float(np.abs(values).max()))

    @property
    def max_modulus(self) -> float:
        """Largest modulus among the values evaluated so far, 0.0 before any."""
        return self._max_modulus

    @property
    def n_evals(self) -> int:
        """Configurations passed to the wrapped function."""
        return len(self._cache)

    @property
    def n_requests(self) -> int:
        """Configurations asked for, whether evaluated or cached."""
        return self._n_requests

    @property
    def n_hits(self) -> int:
        """Requests served from the cache."""
        return self._n_requests - len(self._cache)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self._element_function!r}, "
            f"n_evals={self.n_evals}, n_requests={self.n_requests})"
        )


def _not_finite(value: complex, key: Tuple[int, ...]) -> ValueError:
    """The error for a value that is not finite."""
    return ValueError(
        f"element_function returned {value} at {key}; values must be finite."
    )


def _prefix_products(
    cores: Sequence[np.ndarray], prefixes: Sequence[Sequence[int]]
) -> np.ndarray:
    """Products of 3-D ``cores`` at each prefix, one row per prefix.

    Returns:
        numpy.ndarray: Array of shape ``(len(prefixes), r)``, where ``r`` is
        the last bond of ``cores``.
    """
    sites = np.array(prefixes, dtype=np.intp).reshape(len(prefixes), len(cores))
    products = np.ones((len(prefixes), 1, 1))
    for site, core in enumerate(cores):
        products = products @ core[:, sites[:, site], :].transpose(1, 0, 2)
    return products[:, 0, :]


def tt_as_black_box(train: tensor_train.TensorTrain) -> BlackBox:
    """Wrap a tensor train so that TCI can sample it like any other function.

    The box is batched: the elements of one request are contracted from the
    cores together.

    Args:
        train: Tensor train in TT format.

    Raises:
        WrongTTType: If the train is in tensor train matrix format, whose
            elements are addressed by index pairs rather than single indices.

    Returns:
        BlackBox: Sampler over the elements of ``train``.
    """
    if train.is_ttm():
        raise tensor_train.WrongTTType(
            "Tensor cross interpolation samples a tensor train, "
            "not a tensor train matrix."
        )
    cores = [core[:, :, 0, :] for core in train.cores]
    return BlackBox(
        lambda configurations: _prefix_products(cores, configurations)[:, 0],
        batched=True,
    )
