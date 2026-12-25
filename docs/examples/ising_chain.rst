Critical Ising chain
====================

The Ising chain in a transverse field is a row of :math:`d` spins. Each one is
coupled to its neighbours and to a field across the coupling direction:

.. math::

   H = -\sum_{s=0}^{d-2} Z_s Z_{s+1} - \sum_{s=0}^{d-1} X_s, \qquad
   Z = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}, \quad
   X = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}.

With coupling and field of equal strength the chain is critical: in the limit
of a long chain the gap between the two lowest eigenvalues closes. The script
computes the four lowest eigenpairs with :func:`ttnumpy.amen_eig` for chains
of 10, 20 and 50 spins. At :math:`d = 50` the matrix has
:math:`2^{50} \approx 1.1 \cdot 10^{15}` rows. The model has an exact solution,
so the results can be checked at any length.

**The operator.** Every term is a product of single-spin matrices. Their sum
is a tensor train matrix of bond dimension 3. The bond index records how far a
term has come: 0 before it, 1 between the two :math:`Z` of a coupling and 2
after it. Every core between the first and the last is the block matrix

.. math::

   \begin{pmatrix} I & -Z & -X \\ 0 & 0 & Z \\ 0 & 0 & I \end{pmatrix}.

The first core is its first row, the last core its last column.
:doc:`ghz_state` builds the chain without the field by TT-SVD of the dense
matrix, which is not possible at this size.

**The exact levels.** The chain is equivalent to :math:`d` independent
fermions [P1970]_ with energies

.. math::

   \varepsilon_j = 4 \sin \frac{(2j - 1) \pi}{4d + 2}, \qquad j = 1, \ldots, d.

The lowest eigenvalue is
:math:`E_0 = -\tfrac12 \sum_j \varepsilon_j = 1 - 1 / \sin \frac{\pi}{4d + 2}`,
with no fermion present. The next levels add :math:`\varepsilon_1`,
:math:`\varepsilon_2` and :math:`\varepsilon_1 + \varepsilon_2` to it.

**The solver.** :math:`H` is symmetric, so the script passes
``hermitian=True``. The four states are computed together. With
``residual_tol`` set, ``converged`` means that every residual was checked
(:ref:`eig-stopping`).

**Checking the eigenvectors.** The operator
:math:`F = X \otimes X \otimes \cdots \otimes X` flips all spins and commutes
with :math:`H`. Every eigenvector here is therefore also an eigenvector of
:math:`F`, with the eigenvalue :math:`+1` for an even number of fermions and
:math:`-1` for an odd number. The four states must have the parities
:math:`+1, -1, -1, +1`. The script computes
:math:`\langle x | F | x \rangle` for each of them.

**Bond dimensions.** The four states share all cores but one, which takes a
bond of 52 at :math:`d = 50`. After ``truncate`` with a relative error of
:math:`10^{-5}` a single state needs 21 to 28. These bonds grow slowly with
the length of the chain.

**The gaps.** For long chains
:math:`\varepsilon_j \approx (2j - 1) \pi / d`. The gaps to the lowest level,
multiplied by :math:`d / \pi`, tend to 1, 3 and 4. The last table shows how they
approach these limits.

Script
------

:download:`ising_chain.py <../../examples/ising_chain.py>`

.. literalinclude:: ../../examples/ising_chain.py
   :language: python
   :linenos:
   :lines: 4-

Output
------

.. code-block:: text

   d = 10, converged after 2 sweeps, bond 26 for all states
         eigenvalue            exact    error    parity  bond
      -12.381490000    -12.381490000    3e-12  1.000000     9
      -12.082569625    -12.082569625    4e-12 -1.000000    10
      -11.491406264    -11.491406264    6e-12 -1.000000    12
      -11.192485889    -11.192485889    7e-12  1.000000    12

   d = 20, converged after 2 sweeps, bond 36 for all states
         eigenvalue            exact    error    parity  bond
      -25.107797112    -25.107797112    8e-11  1.000000    13
      -24.954586177    -24.954586177    9e-11 -1.000000    14
      -24.649063410    -24.649063410    1e-10 -1.000000    18
      -24.495852475    -24.495852475    9e-11  1.000000    19

   d = 50, converged after 2 sweeps, bond 52 for all states
         eigenvalue            exact    error    parity  bond
      -63.301189155    -63.301189155    6e-10  1.000000    21
      -63.238981907    -63.238981908    7e-10 -1.000000    24
      -63.114627593    -63.114627594    1e-09 -1.000000    28
      -63.052420345    -63.052420346    2e-09  1.000000    28

   gaps to the lowest level, times d / pi
   d =  10   0.9515   2.8332   3.7847
   d =  20   0.9754   2.9204   3.8958
   d =  50   0.9901   2.9692   3.9593
   limit     1.0000   3.0000   4.0000

Reference
---------

.. [P1970] P. Pfeuty, *The one-dimensional Ising model with a transverse
   field*, Ann. Phys. 57(1), 79–90, 1970.
   https://doi.org/10.1016/0003-4916(70)90270-8
