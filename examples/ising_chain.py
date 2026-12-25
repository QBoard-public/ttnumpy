# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Lowest states of the critical Ising chain with the AMEn eigensolver.

Builds H = -sum_s Z_s Z_{s+1} - sum_s X_s on an open chain from its cores and
computes the four lowest eigenpairs for several lengths. The eigenvalues are
compared with the exact solution by free fermions. The eigenvectors are checked
through their residuals and their parity under the global spin flip.
"""

import numpy as np

import ttnumpy as tt

LENGTHS = (10, 20, 50)
ERROR_THRESHOLD = 1e-6
RESIDUAL_TOL = 1e-4
ROUNDING_ERROR = 1e-5
PARITIES = (1, -1, -1, 1)  # one factor -1 for each fermion

I = np.eye(2)
X = np.array([[0.0, 1.0], [1.0, 0.0]])
Z = np.diag([1.0, -1.0])


def ising_chain(n_sites):
    """-sum Z Z - sum X from its cores.

    The bond index is 0 before the term, 1 between the two Z of a coupling and
    2 after the term.
    """
    core = np.zeros((3, 2, 2, 3))
    core[0, :, :, 0] = core[2, :, :, 2] = I
    core[0, :, :, 1], core[1, :, :, 2] = -Z, Z
    core[0, :, :, 2] = -X
    return tt.TensorTrain([core[:1]] + [core] * (n_sites - 2) + [core[:, :, :, 2:]])


def exact_levels(n_sites):
    """Four lowest eigenvalues: no fermion, the first, the second and both."""
    angle = np.pi / (4 * n_sites + 2)
    ground = 1 - 1 / np.sin(angle)
    first, second = 4 * np.sin(angle), 4 * np.sin(3 * angle)
    return ground + np.array([0.0, first, second, first + second])


def parity(state):
    """<x|F|x> for the global spin flip F = X x X x ... x X."""
    flip = tt.TensorTrain([X.reshape((1, 2, 2, 1))] * len(state))
    product = state.transpose(conjugate=True) @ (flip @ state)
    return product.get_full_tensor()


gaps = {}
for d in LENGTHS:
    levels, states, info = tt.amen_eig(
        ising_chain(d),
        4,
        hermitian=True,
        error_threshold=ERROR_THRESHOLD,
        residual_tol=RESIDUAL_TOL,
        return_info=True,
        seed=0,
    )
    gaps[d] = levels[1:] - levels[0]
    exact = exact_levels(d)
    # the states share the bonds of the block, one state alone needs less
    states = [state.truncate(error=ROUNDING_ERROR) for state in states]

    print(
        f"d = {d}, {info.stop_reason} after {info.num_sweeps_run} sweeps, "
        f"bond {info.max_bonds[-1]} for all states"
    )
    print(f"{'eigenvalue':>16} {'exact':>16} {'error':>8} {'parity':>9} {'bond':>5}")
    for level, value, state, sign in zip(levels, exact, states, PARITIES):
        flipped = parity(state)
        print(
            f"{level:16.9f} {value:16.9f} {abs(level - value):8.0e} "
            f"{flipped:9.6f} {state.max_rank:5d}"
        )
        assert abs(level - value) < 1e-8 * abs(value)
        assert abs(flipped - sign) < 1e-6
    assert info.converged
    print()

print("gaps to the lowest level, times d / pi")
for d in LENGTHS:
    print(f"d = {d:3d} " + " ".join(f"{gap * d / np.pi:8.4f}" for gap in gaps[d]))
print("limit   " + " ".join(f"{limit:8.4f}" for limit in (1, 3, 4)))
