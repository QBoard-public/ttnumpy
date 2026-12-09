# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Variable-coefficient operator applied to a grid function, by randomized products.

Builds A = diag(c) L, where L is the five-point Laplacian on 2^N x 2^N
interior points of the unit square in quantized tensor train format and c a
coefficient with six Gaussian bumps. Then applies A to a sum of twenty sine
modes. Both products are rounded by the randomized method without building
them. max_rank starts at a guess and is doubled while a bond of the result
equals it. A is compared with the built product. A u is compared with c times
the Laplacian of the modes, which the eigenvalues of L give in closed form.
"""

import numpy as np

import ttnumpy as tt

N = 12
OPERATOR_ERROR = 1e-12
ERROR = 1e-8
FIRST_GUESS = 16

size = 2**N
h = 1.0 / (size + 1)
points = h * np.arange(1, size + 1)

I = np.eye(2)
J = np.array([[0.0, 1.0], [0.0, 0.0]])  # one bit of i -> i + 1, no carry
O = np.zeros((2, 2))


def ttm_core(blocks):
    """Tensor train matrix core from rows of 2 x 2 blocks, one per pair of bonds."""
    core = np.zeros((len(blocks), 2, 2, len(blocks[0])))
    for left, row in enumerate(blocks):
        for right, block in enumerate(row):
            core[left, :, :, right] = block
    return core


def laplacian_1d(n_bits, step):
    """-d^2/dx^2 on 2^n_bits points with zero ends, most significant bit first."""
    first = ttm_core([[I, J, J.T]])
    middle = ttm_core([[I, J, J.T], [O, J.T, O], [O, O, J]])
    last = ttm_core([[2 * I - J - J.T], [-J.T], [-J]]) / step**2
    return tt.TensorTrain([first] + [middle] * (n_bits - 2) + [last])


def qtt(values):
    """Quantized tensor train of 2^N samples."""
    return tt.tt_svd(values.reshape([2] * N), error=1e-14)


def gaussian(center):
    """exp(-(t - center)^2 / 0.01) at the grid points t."""
    return qtt(np.exp(-((points - center) ** 2) / 0.01))


def sine(frequency):
    """sin(frequency pi t) at the grid points t."""
    return qtt(np.sin(frequency * np.pi * points))


def eigenvalue_1d(frequency):
    """Eigenvalue of -d^2/dx^2 on the grid for the samples of sin(frequency pi x)."""
    return 4 / h**2 * np.sin(frequency * np.pi * h / 2) ** 2


def rounded_dot(lhs, rhs, error, reference):
    """lhs @ rhs rounded to ``error`` by the randomized method, with its error.

    max_rank starts at FIRST_GUESS and is doubled while a bond of the result
    equals it. Prints the largest bond and the error against ``reference``
    for every max_rank.
    """
    unbuilt = max(p * q for p, q in zip(lhs.bonds, rhs.bonds))
    print(f"bonds: factors {lhs.max_rank} and {rhs.max_rank}, product {unbuilt}")
    print(f"{'max_rank':>10} {'largest bond':>13} {'error':>9}")
    max_rank = FIRST_GUESS
    while True:
        result = lhs.dot(
            rhs,
            truncate=True,
            error=error,
            max_rank=max_rank,
            method="randomized",
            seed=0,
        )
        distance = (result - reference).tt_norm() / reference.tt_norm()
        print(f"{max_rank:10d} {result.max_rank:13d} {distance:9.1e}")
        if result.max_rank < max_rank:
            return result, distance
        max_rank *= 2


laplacian_1 = laplacian_1d(N, h)
identity = tt.TensorTrain([I.reshape((1, 2, 2, 1))] * N)
laplacian = tt.kron(laplacian_1, identity) + tt.kron(identity, laplacian_1)

centers = [(0.3, 0.3), (0.7, 0.4), (0.5, 0.7), (0.2, 0.8), (0.8, 0.8), (0.4, 0.5)]
coefficient = tt.ones([2] * (2 * N))
for x0, y0 in centers:
    coefficient = coefficient + tt.kron(gaussian(x0), gaussian(y0)) * 0.5
coefficient = coefficient.truncate(error=1e-12)

rng = np.random.default_rng(0)
u = tt.zeros([2] * (2 * N))
laplacian_u = tt.zeros([2] * (2 * N))
for k in range(1, 21):
    p, q = rng.integers(1, 40, size=2)
    mode = tt.kron(sine(p), sine(q)) * (1.0 / k)
    u = u + mode
    laplacian_u = laplacian_u + mode * (eigenvalue_1d(p) + eigenvalue_1d(q))
u = u.truncate(error=1e-12)
exact = coefficient.multiply(laplacian_u, truncate=True, error=1e-13)

print(f"A = diag(c) @ L on {size} x {size} points, against the built product")
diag_c = tt.diag(coefficient)
operator, operator_distance = rounded_dot(
    diag_c, laplacian, OPERATOR_ERROR, diag_c @ laplacian
)
assert operator_distance < OPERATOR_ERROR

print()
print("A @ u, against c * (L u) from the eigenvalues")
_, product_distance = rounded_dot(operator, u, ERROR, exact)
assert product_distance < ERROR
