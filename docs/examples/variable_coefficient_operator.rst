Variable-coefficient operator
=============================

The operator of a differential equation with a variable coefficient is a
product: a diagonal matrix of coefficient samples times a difference
operator. In tensor train format the bonds of a product are the products of
the bonds of its factors (:ref:`tt-arithmetic`). Applying the operator to a
grid function multiplies them again. This example forms both products with
the randomized method, which does not build them. It checks the result
against a closed form.

**The operator.** On the unit square with zero boundary values,

.. math::

   A u = -c(x, y) \, \Delta u, \qquad
   c(x, y) = 1 + \frac{1}{2} \sum_{k=1}^{6}
   e^{-((x - x_k)^2 + (y - y_k)^2) / 0.01},

with six bumps centred at the points :math:`(x_k, y_k)` listed in the script.
Five-point finite differences on :math:`K \times K` interior points,
:math:`K = 2^{12}`, :math:`h = 1 / (K + 1)`, give

.. math::

   A = \mathrm{diag}(c_h) \, L, \qquad L = L_1 \otimes I + I \otimes L_1,

with :math:`L_1` and the quantization of :doc:`poisson_2d`. Each bump is the
product of a function of :math:`x` and a function of :math:`y`, so its
samples are the Kronecker product of two trains of 12 cores. Their sum
:math:`c_h`, rounded at :math:`10^{-12}`, has bond 28. ``tt.diag`` turns it
into a TTM with the same bonds.

**The grid function and the closed form.** The function is a sum of twenty
sine modes,

.. math::

   u = \sum_{k=1}^{20} \frac{1}{k} \sin(p_k \pi x) \sin(q_k \pi y),

with :math:`p_k, q_k` drawn from :math:`1, \ldots, 39`. Its samples have bond
32. Every mode is an eigenvector of :math:`L` with eigenvalue
:math:`\lambda_k = (4 / h^2) \big( \sin^2(p_k \pi h / 2) + \sin^2(q_k \pi h /
2) \big)`, so

.. math::

   A u = c_h \odot \sum_{k=1}^{20} \frac{\lambda_k}{k}
   \sin(p_k \pi x) \sin(q_k \pi y)

on the grid. The script builds this train from the modes and compares
:math:`A u` with it.

**The rank check.** ``dot`` with ``method="randomized"`` needs ``max_rank``.
The bond of the result is not known beforehand. The script starts at 16 and
doubles ``max_rank`` while a bond of the result equals it, as described in
the section "Randomized rounding" of :doc:`../user_guide/tt_numerics`. The
two products are :math:`\mathrm{diag}(c_h) \, L` (a TTM times a TTM) and
:math:`A u` (a TTM times a TT).

**The tolerance of the operator.** If :math:`A` has a relative error
:math:`\varepsilon` in the Frobenius norm, the relative error of :math:`A u`
is at most :math:`\varepsilon \, \|A\|_F \, \|u\|_F / \|A u\|_F`. Here that factor
is :math:`2.1 \cdot 10^7`: the entries of :math:`L` grow as :math:`1 / h^2`,
while :math:`u` is smooth. The operator is therefore rounded at
:math:`10^{-12}` and :math:`A u` at :math:`10^{-8}`. With the operator rounded
at :math:`10^{-8}` instead, its error is :math:`3.2 \cdot 10^{-9}`, while
:math:`A u` differs from the closed form by :math:`1.5 \cdot 10^{-5}` and has
bonds up to 134.

**Results.** :math:`\mathrm{diag}(c_h) \, L` has bonds up to 112. With
``max_rank`` 16 and 32 the largest bond of the result equals the cap. At 64
it is 39 and the result differs from the built product by
:math:`2.8 \cdot 10^{-13}`.

:math:`A u` has bonds up to 1248. Its cores would hold
:math:`1.8 \cdot 10^7` numbers, more than the :math:`1.7 \cdot 10^7` entries
of the grid function. With ``max_rank`` 16 and 32 the result differs from the
closed form by :math:`7.1 \cdot 10^{-2}` and :math:`1.1 \cdot 10^{-2}`. At 64
the largest bond equals the cap, although the error is already
:math:`4.6 \cdot 10^{-9}`. At 128 the largest bond is 64 with the same error.
The bond the result needs is 64, which the check cannot tell from a run at
``max_rank=64``. The direct method gives the same bonds and error.

Script
------

:download:`variable_coefficient_operator.py <../../examples/variable_coefficient_operator.py>`

.. literalinclude:: ../../examples/variable_coefficient_operator.py
   :language: python
   :linenos:
   :lines: 4-

Output
------

.. code-block:: text

   A = diag(c) @ L on 4096 x 4096 points, against the built product
   bonds: factors 28 and 4, product 112
     max_rank  largest bond     error
           16            16   4.6e-03
           32            32   5.9e-09
           64            39   2.8e-13

   A @ u, against c * (L u) from the eigenvalues
   bonds: factors 39 and 32, product 1248
     max_rank  largest bond     error
           16            16   7.1e-02
           32            32   1.1e-02
           64            64   4.6e-09
          128            64   4.6e-09
