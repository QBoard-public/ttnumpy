Eigenvalue problems
===================

.. _eig-intro:

Introduction
------------

This part computes a few eigenpairs of an operator in TTM format,

.. math::

   A x_j = \lambda_j x_j, \qquad j = 1, \ldots, K,

at the lower or the upper end of the spectrum, with every eigenvector in
tensor-train format. The solver is :func:`ttnumpy.amen_eig`. It follows the
block method of [DKOS2014]_ with the residual enrichment of AMEn. It sweeps
over the cores as the solvers of :doc:`linear_systems` do, with a small
eigenvalue problem in place of the small linear system.

As an example, take :math:`d` harmonic oscillators in a row, each coupled to
its neighbours:

.. math::

   H = \sum_{k=1}^{d} \frac{p_k^2 + q_k^2}{2} + c \sum_{k=1}^{d-1} q_k q_{k+1}.

In the basis of the first :math:`n` states of each oscillator, :math:`q_k` is
a tridiagonal matrix and the first sum is diagonal. The operator has bond
dimension 3:

.. code-block:: python

   import numpy as np
   import ttnumpy as tt

   d, n, c = 10, 12, 0.3

   q = np.diag(np.sqrt(np.arange(1, n) / 2), 1)
   q = q + q.T
   core = np.zeros((3, n, n, 3))
   core[0, :, :, 0] = core[2, :, :, 2] = np.eye(n)
   core[0, :, :, 1] = c * q                          # coupling, left site
   core[1, :, :, 2] = q                              # coupling, right site
   core[0, :, :, 2] = np.diag(np.arange(n) + 0.5)    # single oscillator
   H = tt.TensorTrain([core[:1]] + [core] * (d - 2) + [core[:, :, :, 2:]])

   values, vectors, info = tt.amen_eig(
       H, 3, hermitian=True, residual_tol=1e-5, return_info=True, seed=0
   )
   print(values)              # [4.88938997 5.54077635 5.59312847]
   print(info.stop_reason)    # converged

:math:`H` is a matrix with :math:`12^{10} \approx 6.2 \cdot 10^{10}` rows. The
exact values are known, since the chain separates into independent
oscillators with frequencies
:math:`\omega_j = \sqrt{1 + 2c \cos(j \pi / (d + 1))}`. The lowest eigenvalue
is :math:`\tfrac12 \sum_j \omega_j` and the next two add the two smallest
frequencies to it. The computed values agree with these to
:math:`5 \cdot 10^{-12}`.

``which="highest"`` computes the other end of the spectrum. The eigenvalues
are ordered with their sign, not by modulus. ``"lowest"`` returns them in
ascending order and ``"highest"`` in descending order.

:doc:`../examples/ising_chain` is a complete script on 50 sites, with checks of
the eigenvectors.

.. _eig-algorithm:

How the solver works
--------------------

The local problem
~~~~~~~~~~~~~~~~~

Fix all cores but one and make them orthogonal, so that the vector is
:math:`x = F u` with a free core :math:`u` and a matrix :math:`F` with
orthonormal columns. The Rayleigh quotient of :math:`x` is then that of a
small matrix:

.. math::

   \frac{x^\dagger A x}{x^\dagger x} = \frac{u^\dagger B u}{u^\dagger u},
   \qquad B = F^\dagger A F.

:math:`B` is the matrix of the ALS step in :ref:`tt-solvers`, built from the
same environments. For a Hermitian operator the minimum over :math:`u` is the
lowest eigenvalue of :math:`B`, so each step solves :math:`B u = \lambda u`
and can only lower the value. A general operator has no such minimum. The
step still solves the eigenvalue problem of :math:`B`, but nothing guarantees
that the value improves.

Several states at once
~~~~~~~~~~~~~~~~~~~~~~

The :math:`K` eigenvectors share all cores but one. That core, the centre,
has an extra index for the state, so a local solve returns :math:`K` vectors
:math:`u_1, \ldots, u_K` together. An SVD then splits the centre, with the
left bond and the mode as rows, the right bond and the state as columns. The
left factor becomes a shared core. The rest is multiplied into the next core,
which becomes the new centre and carries the state index on.

The states are computed together, so close or equal eigenvalues need no
special treatment. An eigenvalue of multiplicity :math:`m` takes :math:`m` of
the :math:`K` states.

The price is a larger bond. The shared cores have to represent all states, so
every returned eigenvector has the bonds of the whole block.
:meth:`~ttnumpy.TensorTrain.truncate` reduces them afterwards. In the example:

.. code-block:: python

   print(max(vectors[0].bonds))                               # 43
   print([max(v.truncate(1e-6).bonds) for v in vectors])      # [14, 22, 25]

Residual enrichment
~~~~~~~~~~~~~~~~~~~

With one state, the SVD cannot raise a bond, exactly as in ALS. As in the
:ref:`AMEn linear solver <amen-solver>`, each solved core is truncated and
then widened by directions taken from the residual. For a block of states
:math:`X` with orthonormal columns the residual is

.. math::

   R = A X - X T, \qquad T = X^\dagger A X.

It is zero exactly when the states span an invariant subspace of :math:`A`,
which is the case for a set of eigenvectors. A separate train of rank
``kickrank`` follows :math:`R` through the sweeps. [KSU2014]_ studies this
kind of enrichment for symmetric eigenvalue problems. The enrichment leaves the
states unchanged and gives the next local problem more room.

For the lowest state of the example, starting from a train of bond dimension
1, the solver without enrichment (``kickrank=0``) stays at bond 1 with an
error of 0.11. With the default ``kickrank=4`` the bond grows to 18 in three
sweeps and the error is :math:`5 \cdot 10^{-12}`.

.. _eig-hermitian:

Hermitian and general operators
-------------------------------

``hermitian=True`` declares the operator Hermitian (symmetric, for a real
one). The solver checks this and raises an error if it does not hold. The
default, ``hermitian=False``, accepts any square operator.

**Use a Hermitian operator whenever the problem allows it.** Even when the
operator is Hermitian, the option matters, since the default does not detect
it.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * -
     - ``hermitian=True``
     - ``hermitian=False``
   * - Eigenvalues
     - real, ordered by value
     - complex, ordered by real part
   * - Eigenvectors
     - orthonormal
     - unit norm, not orthogonal in general
   * - Bonds too small
     - values are upper bounds of the lowest eigenvalues
     - values can be far from any eigenvalue
   * - Residual :math:`\rho = \|A x - \lambda x\|`
     - an eigenvalue lies within :math:`\rho` of :math:`\lambda`
     - the nearest eigenvalue can be much further away
   * - Large local problems
     - LOBPCG with a preconditioner
     - ARPACK without one

(For ``which="highest"`` the values are lower bounds of the highest
eigenvalues.)

Some operators that are not symmetric become so after a change of variables.
One example is convection-diffusion with a constant velocity,
:math:`-u'' + v u'`. Its difference matrix has constant entries :math:`l`
below the diagonal and :math:`u` above it. When both have the same sign, the
diagonal matrix :math:`D` with entries
:math:`t^i`, :math:`t = \sqrt{l / u}`, makes :math:`D^{-1} A D` symmetric with
the same eigenvalues. The entries :math:`t^i` form a train of bond dimension
1, so the change leaves the bonds of :math:`A` as they are:

.. code-block:: python

   bits, velocity = 9, 30.0
   size, modes = 2**bits, [2] * bits
   step = 1 / (size + 1)
   lower = -1 / step**2 - velocity / (2 * step)
   upper = -1 / step**2 + velocity / (2 * step)

   matrix = np.diag(np.full(size, 2 / step**2))
   matrix += np.diag(np.full(size - 1, lower), -1)
   matrix += np.diag(np.full(size - 1, upper), 1)
   A = tt.tt_svd(
       matrix.reshape(modes * 2),
       error=1e-14,
       physical_indexes=[(2, 2)] * bits,
       ttm=True,
   )

   t = np.sqrt(lower / upper)
   scale = tt.tt_svd((t ** np.arange(size)).reshape(modes))
   inverse = tt.tt_svd((t ** -np.arange(size)).reshape(modes))
   symmetric = tt.diag(inverse) @ A @ tt.diag(scale)

   general = tt.amen_eig(A, 1, return_info=True, seed=0)
   better = tt.amen_eig(symmetric, 1, hermitian=True, return_info=True, seed=0)
   print(general[2].num_sweeps_run, better[2].num_sweeps_run)    # 14 3

   x = tt.diag(scale) @ better[1][0]    # eigenvector of A

.. _eig-stopping:

Stopping and checking the result
--------------------------------

The run stops when the eigenvalues have *settled*: between two sweeps none of
them changed by more than ``eigenvalue_tol`` times their largest modulus. With
``hermitian=True`` they have also settled when their sum stops falling, since
only rounding and truncation can prevent that.

Settled values need not be accurate. With a small ``max_rank`` they settle at
the best value those bonds allow. ``residual_tol`` tests the result itself. It
bounds the relative residual of every eigenpair,

.. math::

   \frac{\|A x - \lambda x\|_2}{a}, \qquad a = \frac{\|A\|_F}{\sqrt{N}},

where :math:`N` is the number of rows of :math:`A`. The number :math:`a` is
the root mean square of the singular values, a typical size of the operator.
It is returned as ``info.operator_norm``.

.. list-table::
   :header-rows: 1
   :widths: 60 20 20

   * - How the run ended
     - ``stop_reason``
     - Warning
   * - settled, all residuals within ``residual_tol``
     - ``converged``
     - no
   * - settled, a residual above ``residual_tol``
     - ``stagnated``
     - yes
   * - settled, no ``residual_tol`` given
     - ``stagnated``
     - no
   * - still changing after ``max_sweeps``
     - ``max_sweeps``
     - yes

As in the linear solvers, a run is never ``converged`` without
``residual_tol``.

The test finds results spoiled by small bonds. For 40 random general
operators on 7 sites with 4 states each and ``residual_tol=1e-6``, all runs
converged without a rank cap. With ``max_rank=8`` none did.

For a Hermitian operator the residual is a cautious measure. The error of the
eigenvalue is of the order of its square, so a residual of :math:`10^{-5}`
often comes with an eigenvalue that is right to many more digits.

.. _eig-missed:

The lowest state can be missed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A small residual shows that :math:`\lambda` and :math:`x` are close to an
eigenpair, for a Hermitian operator. It does not show that :math:`\lambda` is
the *lowest* eigenvalue. A sweep changes one core at a time. When another
state is lower but differs in many cores at once, no single step may lead
there. The residual at the current state is already zero, so it gives no
direction either.

This happens most easily for diagonal operators with many competing states.
An example is 14 two-valued variables in which every pair is coupled with a
random sign and strength. For 60 such operators, the number of runs that
missed the lowest eigenvalue was:

==============  ================
States          Missed, of 60
==============  ================
1               41
4               17
8               10
16              1
==============  ================

Every missed run with 1 or 4 states had a residual below :math:`10^{-10}` and
ended as ``converged`` with ``residual_tol=1e-6``. Two things help:

- **More states than needed.** The block then holds several candidates at
  once. The extra ones can be thrown away.
- **Several seeds.** Taking the lowest value over 5 seeds with one state left
  10 of the 60 operators wrong. Over 20 seeds none was wrong.

Raising ``kickrank`` to 12 hardly changed the numbers. The effect fades when
the terms of the operator stop commuting. With 10 variables and a transverse
field added, one state missed the lowest eigenvalue in 21 of 40 runs at field
strength 0.01, in 15 at 0.1 and in none at 0.5. In 100 chains of 6 sites with
random Hermitian matrices as terms, it was found every time.

.. _eig-parameters:

Choosing the parameters
-----------------------

``num_eigenpairs``
  Ask for a few more than needed when eigenvalues are close or when missing
  the lowest one would matter (:ref:`eig-missed`). The bonds and the cost grow
  with the number of states.

``error_threshold`` and ``max_rank``
  These set the bonds, hence the accuracy and the cost. ``error_threshold``
  is the relative cutoff of the singular values. ``max_rank`` is a hard cap
  that the enrichment respects too. For the three states of the example, the
  largest residual and the error of the lowest eigenvalue are:

  ==========================  ==========  =================  ================
  Setting                     Bond        Residual           Error
  ==========================  ==========  =================  ================
  ``error_threshold=1e-3``    13          1e-04              3e-06
  ``error_threshold=1e-5``    25          2e-06              7e-10
  ``error_threshold=1e-7``    43          1e-07              2e-12
  ``max_rank=6``              6           1e-03              4e-04
  ``max_rank=10``             10          9e-05              3e-06
  ``max_rank=20``             20          2e-06              3e-09
  ==========================  ==========  =================  ================

``residual_tol``
  The table shows what the two settings above allow. With the default
  ``error_threshold=1e-7``, the residual is :math:`10^{-7}` for the
  oscillators and :math:`10^{-5}` for a critical Ising chain of 50 sites.
  :math:`10^{-5}` is a reasonable first choice.

``kickrank``
  The default of 4 rarely needs a change. A larger value can save a sweep and
  makes each sweep more expensive.

``direct_solve_size``
  Local problems up to this size are solved as explicit matrices, the larger
  ones iteratively. For a general operator on a fine grid the iterative solves
  can fail, since they have no preconditioner. ``info.local_inexact`` counts
  the failures. A larger ``direct_solve_size`` avoids them at the cost of
  memory.

``x0`` and ``seed``
  The start is a random train, fixed by ``seed``. A solution of a similar
  problem is a better start and can be passed as ``x0``.

.. _eig-limits:

Fine grids and zero eigenvalues
-------------------------------

**Fine grids.** The largest eigenvalue of a discretized Laplacian on
:math:`N` points grows like :math:`4 N^2` while the lowest ones stay the same.
Rounding errors are proportional to the largest one, so on finer grids fewer
digits of the lowest eigenvalues survive. For :math:`-u''` in QTT format
(:ref:`qtt`), the relative error of the three lowest eigenvalues is:

==============  ================
Points          Relative error
==============  ================
:math:`2^{8}`   3e-12
:math:`2^{12}`  6e-10
:math:`2^{16}`  3e-07
:math:`2^{20}`  2e-05
==============  ================

The residual does not show this, since it is relative to the size of the
operator. It is about :math:`10^{-8}` or smaller in all four rows.

**An eigenvalue equal to zero.** The stationary state of a Markov process is
an eigenvector to the eigenvalue 0. When it is the only one computed, the
change between sweeps is compared with a value that shrinks to zero itself, so
the run can continue to ``max_sweeps`` although the value is right. Adding a
multiple :math:`s` of the identity gives the comparison a scale:

.. code-block:: python

   s = 1.0
   shifted = A + tt.eye(A.row_modes) * s
   values, vectors = tt.amen_eig(shifted, 1, which="highest")
   values = values - s

For an exclusion process on 20 sites this took 4 sweeps instead of 20. The
shift turns ``eigenvalue_tol`` into an absolute tolerance of
``eigenvalue_tol * s``, so :math:`s` should be about the size of the
eigenvalues that matter in the problem. Use it only when the eigenvalue is
known to be zero. A shift that moves the wanted eigenvalue *to* zero has the
opposite effect.

Cost
----

The AMEn column of the table in :ref:`solver-cost` holds for the environments
and for one application of the local operator to one vector. A local solve
works on :math:`K` vectors at once. The explicit matrix is diagonalized instead
of factorized, which is also :math:`O(N^3)` for :math:`N = r^2 n` unknowns. The
bond dimension :math:`r` is that of the block, so it grows with :math:`K`. The
Cost section of the module docstring in ``ttnumpy/solvers/amen_eig.py`` lists
every term.

References
----------

.. [DKOS2014] S. V. Dolgov, B. N. Khoromskij, I. V. Oseledets and
   D. V. Savostyanov, *Computation of extreme eigenvalues in higher dimensions
   using block tensor train format*, Comput. Phys. Commun. 185(4), 1207–1216,
   2014. https://doi.org/10.1016/j.cpc.2013.12.017

.. [KSU2014] D. Kressner, M. Steinlechner and A. Uschmajew, *Low-rank tensor
   methods with subspace correction for symmetric eigenvalue problems*, SIAM
   J. Sci. Comput. 36(5), A2346–A2368, 2014.
   https://doi.org/10.1137/130949919
