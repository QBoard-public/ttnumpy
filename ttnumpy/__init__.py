# Copyright (c) 2026 QBoard LLC. Licensed under the AGPLv3. See LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Public tensor-train API for TTNumPy."""

__version__ = "0.4.0"

from . import interpolation, solvers, tensor_train, utils
from .interpolation.black_box import BlackBox
from .interpolation.sweeps import recompress
from .interpolation.tci import (
    TCIInfo,
    add_global_pivots,
    elementwise,
    find_pivots,
    tci,
)
from .interpolation.tci_form import TensorCI, find_max_abs
from .solvers import (
    LocalSolver,
    SolverInfo,
    StopReason,
    TruncationMode,
    relative_residual,
)

from .solvers.als import als
from .solvers.amen import amen
from .solvers.amen_eig import EigenInfo, amen_eig
from .solvers.mals import mals
from .tensor_train import (
    TensorTrain,
    TensorTrainType,
    canonical_tt,
    diag,
    eye,
    kron,
    ones,
    rand,
    tt_svd,
    zeros,
)

__all__ = [
    "tensor_train",
    "TensorTrain",
    "TensorTrainType",
    "canonical_tt",
    "tt_svd",
    "diag",
    "eye",
    "kron",
    "ones",
    "rand",
    "zeros",
    "solvers",
    "SolverInfo",
    "EigenInfo",
    "StopReason",
    "LocalSolver",
    "TruncationMode",
    "als",
    "amen",
    "amen_eig",
    "mals",
    "relative_residual",
    "interpolation",
    "BlackBox",
    "TCIInfo",
    "TensorCI",
    "add_global_pivots",
    "elementwise",
    "find_max_abs",
    "find_pivots",
    "recompress",
    "tci",
    "utils",
]
