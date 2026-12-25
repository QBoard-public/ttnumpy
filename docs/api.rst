API Reference
=============

Every public entry point, grouped by module. ``ttnumpy`` is the one
most code needs: it re-exports the container, the constructors, the
solvers and tensor cross interpolation, so ``import ttnumpy as tt`` reaches
all of them.

Tensor trains, solvers and interpolation
----------------------------------------

The public surface: the :class:`~ttnumpy.TensorTrain` container, the
constructors, the three linear solvers, the eigensolver, tensor cross
interpolation and the types they report with.

.. automodule:: ttnumpy
   :members:
   :undoc-members:
   :show-inheritance:

Exceptions
----------

Raised by the container and its constructors on malformed input. They live
in ``ttnumpy.tensor_train`` and are not re-exported from
``ttnumpy``, so import them from their defining module.

.. autoexception:: ttnumpy.tensor_train.DimensionMismatch
.. autoexception:: ttnumpy.tensor_train.WrongTTFormat
.. autoexception:: ttnumpy.tensor_train.WrongTTType
.. autoexception:: ttnumpy.tensor_train.AmbiguousFormat

Solver internals
----------------

.. py:module:: ttnumpy.solvers

The solvers are implemented in the ``ttnumpy.solvers``
package — one module per method (``als``, ``mals``, ``amen`` for linear systems,
``amen_eig`` for eigenvalue problems) over a shared
``common`` module holding the environments, the local solves and the
stopping machinery — and are re-exported from ``ttnumpy`` above.
Two-site and one-site local systems live in ``two_site`` and ``one_site``
respectively. :doc:`user_guide/linear_systems` and
:doc:`user_guide/eigenvalue_problems` describe the algorithms.

Interpolation internals
-----------------------

.. py:module:: ttnumpy.interpolation

Tensor cross interpolation is implemented in the ``ttnumpy.interpolation``
package. Its entry points, :func:`~ttnumpy.tci`,
:func:`~ttnumpy.add_global_pivots`, :func:`~ttnumpy.elementwise`,
:func:`~ttnumpy.find_pivots`,
:func:`~ttnumpy.recompress`, :func:`~ttnumpy.find_max_abs`,
:class:`~ttnumpy.TensorCI`,
:class:`~ttnumpy.TCIInfo` and
:class:`~ttnumpy.BlackBox`, are re-exported from ``ttnumpy`` above. The
modules below hold the rest: the sampler in ``black_box``, the pivot lists
of the TCI form in ``tci_form``, the updates and sweeps in ``sweeps`` and
the factorization that selects pivots in ``prrlu``. The ``tci`` module holds
the two drivers, :func:`~ttnumpy.elementwise` and
:func:`~ttnumpy.find_pivots`.
:doc:`user_guide/cross_interpolation` describes the algorithm.

.. automodule:: ttnumpy.interpolation.black_box
   :exclude-members: BlackBox

.. automodule:: ttnumpy.interpolation.tci_form
   :exclude-members: TensorCI

.. automodule:: ttnumpy.interpolation.sweeps
   :exclude-members: recompress

.. automodule:: ttnumpy.interpolation.tci
   :exclude-members: TCIInfo, tci, add_global_pivots, elementwise, find_pivots

.. automodule:: ttnumpy.interpolation.prrlu

Low-level utilities
-------------------

Norms, orthonormalization and SVD-based truncation, used by the container
and the solvers. Most code should prefer the ``TensorTrain`` methods that
wrap these.

.. automodule:: ttnumpy.utils
   :members:
   :undoc-members:
   :show-inheritance:

Logging
-------

Application-facing logging setup. The library attaches no handlers of its
own; call :func:`~ttnumpy.logger_config.setup_logging` once from a script or
CLI, or configure the ``ttnumpy`` logger directly.

.. automodule:: ttnumpy.logger_config
   :members:
   :undoc-members:
   :show-inheritance:

Benchmarks
----------

The benchmark harness. ``benchmarks.poisson_problem`` builds the Poisson
problem in sparse and TT form. ``benchmarks.poisson`` times the TT solvers
against SciPy, PyAMG and PETSc. ``benchmarks.arithmetic`` measures the
arithmetic of tensor trains. This is research and CI tooling rather than
library API.

.. automodule:: benchmarks.poisson_problem
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: benchmarks.poisson
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: benchmarks.arithmetic
   :members:
   :undoc-members:
   :show-inheritance:
