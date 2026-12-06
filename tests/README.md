# Tests

delensalot's MAP reconstruction rests on a handful of linear operators and on conjugate gradient. Conjugate gradient
only works if the Wiener-filter operator is symmetric, and that in turn needs every operator in the chain to come with
its exact adjoint. Most of what is tested here is exactly that: does each operator, and the filter built from them,
satisfy

$$\langle B x, y \rangle = \langle x, B^\dagger y \rangle$$

to numerical precision? A failing adjoint does not crash anything. It shows up as CG plateaus and slightly wrong
Wiener filters, which is why it is worth a test.

| file | what | runtime |
|---|---|---|
| `test_unit_operators.py` | adjointness of every MAP operator, single and chained, one band and two bands | ~1 min |
| `test_unit_filter.py` | the MAP Wiener filter: `fwd_op` symmetry, `calc_prep` vs forward model, preconditioner, CG solution | ~1 min |
| `test_integration_mwe.py` | smoke test: simulation, QE and MAP end to end on the full sky (low resolution, high noise) | ~1–2 min |
| `compare_routes.ipynb` | config route vs iterator route on the same data, stage by stage | minutes |

The unit tests and the smoke test run in CI (`.github/workflows/smoke_test.yaml`) on every push and pull request.

## Running

From the repository root:

```bash
python -m unittest tests/test_unit_operators.py -v
python -m unittest tests/test_unit_filter.py -v
python -m unittest tests/test_integration_mwe.py -v
```

Each unit-test file ends with a summary table. The tolerances are deliberately loose compared to what is achieved: a
healthy run sits many orders of magnitude below them.

## `test_unit_operators.py`

Random Gaussian T, E, B alms (real m = 0), the dot-product identity for each operator, and output shapes for the
operators that map between bands. Lensing uses a deflection field with rms ~1′, birefringence a scale-invariant
field with A_CB = 10⁻⁷. "Two bands" means the operator maps the unlensed band (ℓ ≤ 1000) to the data band (ℓ ≤ 600)
and back. `Secondary` is tested in both orders: rotation then lensing (the joint data model) and lensing then
rotation (the B-mode template order, with a map hand-off between the two).

Example output:

```
================================================================================
  Adjoint test summary  (lmax=1000, two bands: 1000 -> 600)
================================================================================
  Operator                                                   Rel. error         Tol  Status
  ------------------------------------------------------------------------------
  Beam adjoint                                                 5.63e-15    1.00e-12  PASS
  Birefringence adjoint                                        1.44e-14    1.00e-08  PASS
  Birefringence near-isometry                                  8.68e-07    1.00e-04  PASS
  InvNoiseVar adjoint (alm path)                               1.88e-15    1.00e-12  PASS
  InvNoiseVar adjoint (map path)                               2.14e-14    1.00e-12  PASS
  Lensing adjoint                                              7.69e-14    1.00e-08  PASS
  Lensing adjoint, two bands (1000 -> 600)                     7.32e-14    1.00e-08  PASS
  Multiply adjoint (factor=(2+1.5j))                           6.16e-13    1.00e-12  PASS
  Multiply adjoint (factor=3.7)                                1.58e-16    1.00e-12  PASS
  Multiply adjoint (factor=1.0)                                0.00e+00    1.00e-12  PASS
  Secondary birefringence first, one band                      3.67e-14    1.00e-08  PASS
  Secondary birefringence first, two bands (1000 -> 600)       3.33e-14    1.00e-08  PASS
  Secondary lensing first, one band                            2.04e-14    1.00e-08  PASS
  Secondary lensing first, two bands (1000 -> 600)             1.00e-13    1.00e-08  PASS
  ------------------------------------------------------------------------------
  Overall: All passed
================================================================================
```

The near-isometry line checks that the rotation preserves the norm, ‖Fx‖²/‖x‖² − 1, up to the small amount of power
it moves above the band limit (of order the rotation variance).

## `test_unit_filter.py`

A `Filter_3d` built the way the transformer builds it (full sky, isotropic noise, polarization `p`, 1 µK′, 3′ beam),
without a configuration file. The filter solves A x = b with

$$A = D^\dagger B N^{-1} B D + C^{-1}, \qquad b = D^\dagger B N^{-1} d ,$$

D the chain of secondaries, B the beam, N⁻¹ the inverse noise and C the unlensed CMB prior.

- **`fwd_op` symmetry:** ⟨y, Ax⟩ = ⟨Ay, x⟩ at zero fields, with lensing, with rotation then lensing and with lensing
  then rotation, each with one band (600) and two bands (600 → 400)
- **`calc_prep` adjoint:** ⟨calc_prep(d), x⟩ = ⟨d, N⁻¹BDx⟩, i.e. the data vector is built with the same forward model
  as `fwd_op`
- **preconditioner:** at zero fields on the full sky the diagonal preconditioner is the exact inverse, P A x = x, for E and B
- **CG solution:** at zero fields the solve reproduces the analytic Wiener filter C b N⁻¹ d / (1 + C b² N⁻¹) per multipole

Example output:

```
====================================================================================
  MAP filter test summary  (one band 600, two bands 600 -> 400)
====================================================================================
  test                                                                error       tol  status
  ----------------------------------------------------------------------------------
  calc_prep adjoint: lensing, two bands (600 -> 400)               2.08e-13     1e-08  PASS
  calc_prep adjoint: rotate, then lens, two bands (600 -> 400)     1.05e-14     1e-08  PASS
  fwd_op symmetry: lens, then rotate, one band                     2.97e-14     1e-08  PASS
  fwd_op symmetry: lens, then rotate, two bands (600 -> 400)       2.78e-14     1e-08  PASS
  fwd_op symmetry: lensing, one band                               8.38e-15     1e-08  PASS
  fwd_op symmetry: lensing, two bands (600 -> 400)                 1.90e-13     1e-08  PASS
  fwd_op symmetry: rotate, then lens, one band                     2.46e-14     1e-08  PASS
  fwd_op symmetry: rotate, then lens, two bands (600 -> 400)       8.93e-15     1e-08  PASS
  fwd_op symmetry: zero fields, one band                           1.08e-14     1e-08  PASS
  preconditioner P A x = x, zero fields (E)                        1.35e-16     1e-06  PASS
  preconditioner P A x = x, zero fields (B)                        1.03e-16     1e-06  PASS
  CG Wiener filter vs analytic, zero fields (E)                    1.84e-16     1e-06  PASS
  ----------------------------------------------------------------------------------
  Overall: All passed
====================================================================================
```

What a failure looks like: before the lensing adjoint took its input from a map when birefringence follows lensing,
the two "lens, then rotate" lines read 3e-5 (one band) and 2e-3 (two bands). Nothing crashed; the Wiener filter was
just slightly non-symmetric.

## `test_integration_mwe.py`

The full config route on a small full-sky simulation: 10 µK′, 5′ beam, data band ℓ ≤ 1000, unlensed band ℓ ≤ 1500,
nside 1024, 2 MAP iterations. Three jobs, run in order:

1. `generate_sim`: observed E and B finite and non-zero
2. `QE_lensrec`: QE finite, correlated with the input lensing potential (ρ > 0.3 for 10 ≤ L < 200)
3. `MAP_lensrec`: all iterations done, finite, large-scale power within a factor of 3 of the QE, and correlated with
   the input at least as well as the QE

It writes everything to a temporary `$SCRATCH` that is removed at the end.

## Not covered (yet)

- masked sky with inhomogeneous noise inside the filter (the map path of `InverseNoiseVariance` is tested on its own)
- temperature and T+P
- the isotropic `get_wflm` branch and the perturbative (QE) templates
- screening (on `sdev_screening`)
