# Changelog

All notable changes to TTNumPy are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); before 1.0.0 a
minor release may change the API.

## [0.4.0] - 2026-12-25

### Added

- `amen_eig`: the lowest or highest eigenpairs of an operator in TTM format,
  several at a time. The eigenvectors share all cores but one. AMEn
  enrichment adapts the bond dimensions. `hermitian=True` checks the operator
  and returns real eigenvalues and orthonormal eigenvectors. The default takes
  any square operator, orders the eigenvalues by their real parts and returns
  them complex. The run stops when the eigenvalues have settled. As in the
  linear solvers it counts as converged only if the residuals are within
  `residual_tol`, here relative to `||A||_F` over the square root of the size
  of `A`. `EigenInfo` reports the changes between sweeps, the residuals, the
  bond dimensions and the stop reason. On the Laplacian with a Newton
  potential in 10 dimensions with 128 points each, one state settled in two
  sweeps. The new page "Eigenvalue problems" of the user guide describes the
  method, its parameters and its limits.
- `kron`: the Kronecker product of two tensor trains, TT or TTM. Its cores
  are copies of the cores of the first factor followed by those of the
  second. `kron(a, b).matricize()` equals
  `np.kron(a.matricize(), b.matricize())`.
- `diag`: for a TT, the TTM with its entries on the diagonal. For a TTM whose
  cores have equal row and column modes, the TT of its diagonal. The bonds
  are those of the argument. `diag(x).matricize()` equals
  `np.diag(x.matricize())`.
- `find_max_abs`: the entry of largest modulus among those on the crosses of
  the TCI form of a TT, with its index. The crosses are those of
  `TensorCI.from_tensor_train`, one per site. The entry it samples is a
  candidate too, so the modulus is at least `box.max_modulus` of that form.
  The modulus of the entry is a lower bound for the largest modulus of the
  train.
- `find_pivots`: a search for configurations where `|F|` is large, to start
  `tci` from, or, given a TCI form, where the error of its train is large,
  to pass to `add_global_pivots`. It evaluates `F` at random configurations
  and climbs from the best five, one site at a time. It returns the end
  points whose score exceeds `error_threshold` times the largest modulus
  sampled, with their scores. `tci` and `add_global_pivots` do not call it.
  On the narrow bump of the user guide it found the bump in 20 runs out of
  20 with different seeds. A jump misplaced by the train is found but not
  fixed by the configurations it returns.
- `BlackBox(element_function, batched=True)`: the function takes an integer
  array of shape `(m, n_sites)` with one configuration per row and returns
  the `m` values. It is called once per request, with the configurations of the
  request not yet evaluated. A batched version of the user guide's
  introduction runs with 26 calls in place of 156 832.
- `BlackBox.evaluate`: the values at a list of configurations, one request
  each. `tci`, `add_global_pivots` and `find_pivots` request their
  configurations through it.
- `pivot_search="rook"` with `seed` on `tci` and `add_global_pivots`.
  `sweeps.two_site_update` takes `pivot_search` with `rng`. The 2-site update
  then reads whole rows and columns of its slice as a rook search reaches
  them, plus one random column per pivot, instead of the whole slice. The
  pivot error covers only the rows and columns read. `"full"` stays the
  default. On two variables of 1024 nodes the user guide's example read
  35 576 of the 1 048 576 values at the same ranks and error. For the
  function of the guide's introduction it read 23–31% of the values of the
  full search at thresholds 1e-4 to 1e-12, with the same ranks and error.
  `tci` of the shallow-water depth in two cores through `tt_as_black_box`
  read 5–19% of the values and took 0.027 s instead of 0.61 s on
  1024 x 1024 points. On quantics grids and on 4^10 points it read
  0.45–1.19 times as many values and took longer in most runs.
- `prrlu.rook_prrlu`: prrLU with rook pivoting on a matrix read through a
  function of row and column indices, one whole row or column at a time.
- `elementwise`: `tci` of a function of tensor trains, entry by entry. The
  function is called as a NumPy ufunc is, with one array of values per train,
  contracted from the cores of the trains. The run starts from the pivots at
  the middle bond of each train in the form of `TensorCI.from_tensor_train`.
  For `hu / h` on 1024 x 1024 points in two cores with rook search, the
  function received 5.7% of the grid. The user guide's exponential of a
  narrow Gaussian in four variables, which `tci` from the all-zero
  configuration returns as a constant, comes out with a largest error of
  1.1e-10 on 10 000 random entries.
- `utils.randomized_dot`: the left-orthonormal cores of the matrix product of
  two tensor trains on a random sketch, computed from the cores of the two
  trains. The cores of the product are not formed.
- The worked example "Critical Ising chain": the four lowest eigenpairs of the
  transverse-field Ising chain on 10, 20 and 50 sites by `amen_eig`, checked
  against the exact levels and the parities of the states.
- The worked example "Variable-coefficient operator": `diag(c) @ L` on
  4096 x 4096 points and its product with a grid function, both by `dot` with
  `method="randomized"`. `max_rank` is doubled while a bond of the result
  equals it. The result is checked against a closed form.

### Changed

- `TensorTrain.dot` with `truncate=True` and `method="randomized"` no longer
  builds the product with bonds `r * s`. It takes the left-orthonormal cores
  from `utils.randomized_dot`, as `multiply` takes them from
  `utils.randomized_hadamard`. With the same seed the result is that of
  0.3.0 up to rounding. For variable-coefficient operators with bonds 11–51
  applied to a field of bond 64 on 18 binary cores, rounded to bond 64, it
  takes 70–91% less time than `"direct"`. The error is 1.01–1.10 times that
  of `"direct"` in the median over 10 seeds and at most 1.36 times. For
  random operators with bonds 10–60 times trains with bonds 30–70 on 10
  binary cores, the peak memory falls from 23 MiB–4.2 GiB in 0.3.0 to
  1.5–20 MiB.
- `benchmarks.arithmetic`: the rows "operator times vector" of the speed
  table call `dot` with `truncate=True` instead of rounding a built product.
  Four new rows apply a variable-coefficient operator `diag(c) @ L` with
  bonds 11–51 to a field of bond 64.
- `utils.left_svd` and `utils.right_svd` decompose an unfolding with fewer
  rows than columns through its transpose. LAPACK `gesdd` takes up to 2-8 times
  longer on such a matrix than on its transpose. `truncate`,
  `compress_svd` and the arithmetic with `truncate=True` use these sweeps.
- `tt_as_black_box` returns a batched box, which contracts the entries of a
  request from the cores together instead of calling `get_element` for each.
  `tci` of a train of the shallow-water depth through it takes 5.9–8.4 times
  less time: 0.24 s to 0.029 s on 256 x 256 points in two cores, 3.98 s to
  0.61 s on 1024 x 1024, 0.18–0.32 s to 0.023–0.043 s in QTT format.
  `BlackBox` checks and caches the values of a request together. With a
  function of one configuration, `tci` takes 8–21% less time on two cores of
  256–1024 points and on 16 sites of 10 points. In QTT format, where the
  function's own `get_element` takes most of the time, the change is within
  5%.
- `tci` and `add_global_pivots` stop after a half-sweep in which no rank
  grows. Before, every rank had to stay the same. With pivot errors just
  below the threshold the ranks could move by one or two in every
  half-sweep until `max_half_sweeps`.

## [0.3.0] - 2026-11-18

### Added

- `TensorTrain.matricize`: the entries of a TT as a vector, of a TTM as a
  matrix with the row modes as rows and the column modes as columns. It works
  for any number of cores when the result fits in memory.
- `TensorTrain.add`, `multiply` and `dot` take `error` and `max_rank` together
  with `truncate=True` and round the result with them, as `truncate(error,
  max_rank)` does. Given without `truncate=True`, they raise `ValueError`.
- `TensorTrain.truncate` takes `method="randomized"` with `seed` and `options`.
  It orthonormalizes the train on a random sketch with bonds `max_rank` plus an
  oversampling of 10, then truncates with the SVD sweep as before. It needs
  `max_rank`, and `error` bounds the SVD sweep only. `add`, `multiply` and
  `dot` take the same arguments together with `truncate=True`. On trains of
  18 binary cores with bonds 96–685, rounded to bonds 32–80, it takes 9–60%
  less time than `"direct"`. The error is 1.0–1.3 times that of `"direct"` in
  the median over 20 seeds and at most 2.6 times. On trains with bonds close
  to `max_rank + 10` (24 for 22, 48 for 42) it takes 30–38% more time.
- `utils.left_randomized_orthonormalize` and
  `utils.right_randomized_orthonormalize`: the sweeps behind the randomized
  method.
- `TensorTrain.multiply` of two tensor trains with `truncate=True` and
  `method="randomized"` no longer builds the product with bonds `r * s`. It
  takes the left-orthonormal cores from the new `utils.randomized_hadamard`,
  the HaTT-1 algorithm of Sun, Huang, Xiao and Yang (arXiv:2410.04385). For
  factors with bonds 16–64 on 18 binary cores, rounded to bonds 32–64, it
  takes 80–91% less time than building the product and rounding it with
  `"direct"`. The error is 1.05–1.42 times that of `"direct"` in the median
  over 20 seeds and at most 1.7 times.
- `benchmarks.arithmetic`: a benchmark of the arithmetic of tensor trains. Its
  accuracy table compares products, sums, an operator applied to a vector and
  a polynomial of a vector on QTT vectors of up to $2^{40}$ entries with
  NumPy: memory of both forms, error of the train. Its speed table times the
  direct and the randomized rounding on the same workloads. It writes
  Markdown and JSON reports like the Poisson benchmark.

### Changed

- Rounding and building trains with small cores take less time. The
  constructor validates the cores in one pass. `TensorTrain.truncate` copies
  the train once instead of three times. `utils.truncated_bond` and the sweep
  helpers in `utils` make fewer NumPy calls. On trains of 13 binary cores with
  bonds 8–24, truncation takes 8–27% less time and the AMEn and MALS solvers
  take about 8% less.
- `utils.right_orthonormalize` takes a QR factorization of the transposed
  unfolding instead of an RQ factorization. Results of the operations that
  right-orthonormalize a train differ at round-off level: `orthonormalize("right")`,
  `truncate` with the orthogonality centre in the left half, `tt_norm` of a
  train without one, `tt_to_qtt` and the solvers, whose results differ within
  the solver tolerance.
- AMEn computes the cores of its residual train with three matrix products
  instead of one `numpy.einsum` call. When the solution bond was between about
  the operator bond and twice it, `einsum` ran one loop over all eight indices.
  A sweep of AMEn takes 33–44% less time on the 2D Poisson problem of the
  benchmarks (operator bond 6, grids from 128 × 128 to 512 × 512) and 52–88%
  less on QTT finite-element systems with operator bonds 8–63. Solutions
  differ within the solver tolerance, which can change the number of sweeps
  by one.

### Fixed

- `TensorTrain.transpose` no longer marks a train as a TTM when every column
  mode stays 1, as in `x.transpose(cores_ind=[])`. The type now follows the
  rule of the constructor, so it no longer changes on `copy()`.
- `TensorTrain.truncate` on a train of two cores now rounds as on longer
  trains. Its SVD sweep started at the core away from the orthogonality
  centre: `error` removed no bond, while `max_rank` gave errors up to 15 times
  the smallest possible one. The same held for `add`, `multiply` and `dot`
  with `truncate=True`, for `method="randomized"` and for `qtt_to_tt` with two
  groups. `compress_svd(canonical="auto")` now starts its sweep at the end
  nearer to `orth_center`. Results change only for trains of two cores, which
  now end with the centre on the first core as longer trains do, and for
  `compress_svd` on an even number of cores with `orth_center` in the middle.
- A NumPy scalar on the left of a train, as in `np.float64(2.0) * train`, now
  scales the train like a Python scalar. NumPy used to take over the operator
  and raise `ValueError`. For a train of rank 1 with equal modes it returned
  an array of the scaled cores. Other operators with a NumPy object on the
  left, such as `np.float64(2.0) + train`, raise `TypeError` instead of
  `ValueError`.
- `TensorTrain.qtt_to_tt` merges a group of 32 or more QTT cores into one
  core. It raised `ValueError` on NumPy's limit of 64 axes, which a group that
  fits in memory reaches only with modes of size 1. The group is now
  contracted as a matrix, as `matricize` does. Results of the groupings that
  worked before are unchanged.

## [0.2.1] - 2026-11-05

### Fixed

- `TensorTrain.truncate` and `compress_svd` (through `utils.left_svd` and
  `utils.right_svd`) no longer raise `LinAlgError` when LAPACK `gesdd` does not
  converge on an unfolding: that unfolding is decomposed again with `gesvd`
  while a warning is logged. If the unfolding has NaN or infinite entries, a
  `ValueError` says so instead.
- `TensorTrain.get_full_tensor` no longer fails on trains of 32 or more cores
  whose result fits in a NumPy array. Inner products such as
  `x.transpose(conjugate=True).dot(y).get_full_tensor()` work for any number of
  cores.
- `TensorTrain.truncate` and `compress_svd` no longer emit a `RuntimeWarning`
  when the product of the bonds overflows int64. The compression ratio in the
  debug log is computed only at DEBUG level, from per-bond ratios.
- `amen` no longer returns bonds above the largest rank the train can have
  there, the product of the modes on the smaller side. The enrichment of the
  last sweep left such bonds next to the first core; they are now reduced
  exactly, so the solution is unchanged.
- The AMEn section of the user guide no longer says that bonds may exceed
  `max_rank`; the enrichment never exceeds it.

## [0.2.0] - 2026-11-02

First release on PyPI. Changes are relative to 0.1.0, which was installed from
the source repository.

### Added

- Tensor cross interpolation: `tci`, `add_global_pivots`, `recompress`,
  `TensorCI`, `TCIInfo` and `BlackBox`, with the building blocks in
  `ttnumpy.interpolation`.
- A user guide chapter on tensor cross interpolation and five worked examples.
- Cost sections for the ALS, MALS and AMEn solvers.
- `ttnumpy.__version__`.
- `CITATION.cff` with citation metadata.

### Changed

- **Breaking:** `TensorTrain.add` (and `x + y`, `x - y`) no longer rounds the
  result, so ranks add. Call `.truncate()` or pass `truncate=True`.
- **Breaking:** Python 3.11 or newer is required.
- **Breaking:** NumPy 2.3.1 or newer is required (was 2.1.0).
- `TensorTrain.truncate`: the default `error` is `0.0` (was `1e-15`).
- `tt_svd`: the default `error` is `1e-12` (was `0.0`).
- Singular values at or below `n * eps * sigma_1` count as zero when a rank is
  chosen, where `n` is the number of singular values and `eps` the machine
  epsilon of the data's precision. Rounding noise no longer adds to the ranks.
- Tests are no longer installed with the package.
- Developer tools are installed through dependency groups:
  `pip install -e . --group dev` (pip 25.1 or newer).

### Removed

- The `dev`, `docs` and `benchmark` extras. The dependency groups of the same
  names replace them.

### Fixed

- Adding complex tensor-train matrices no longer discards the imaginary part.
