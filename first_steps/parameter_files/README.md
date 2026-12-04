# Parameter files (iterator route)

Scripts that run iterative (MAP) lensing reconstruction directly with delensalot's iterator
classes, without a configuration file: the quadratic estimator (QE) comes from plancklens,
the MAP iterations from `delensalot.core.iterator.cs_iterator` with a `delensalot.core.opfilt.MAP_opfilt_*`
Wiener filter. Everything is set up in one Python file, which you can copy and adapt.

| File | Sky | Data | Filter | Status |
| --- | --- | --- | --- | --- |
| `cmbs4wide_idealized.py` | full sky | polarization, homogeneous noise | `MAP_opfilt_iso_p` (harmonic space) | runs |
| masked sky with noise maps and OBD | | | | in preparation |

## cmbs4wide_idealized.py

CMB-S4 wide-like setup: 1 µK-arcmin in temperature, √2 µK-arcmin in polarization, 1 arcmin beam,
CMB multipoles 30 ≤ ℓ ≤ 3000, lensing reconstructed to L = 4000, nside 2048.
The simulations are Gaussian lensed CMB skies (plancklens `cmbs.sims_cmb_len`, lensed with lenspyx)
plus white noise. They are generated on the fly and cached, so nothing needs to be downloaded.

### Requirements

- delensalot, plancklens and lenspyx installed
- ducc0 ≤ 0.39 with lenspyx 2.0.x (ducc0 0.42 fails in `plancklens.qresp` with a dtype mismatch)

### Environment

| Variable | Meaning | Default |
| --- | --- | --- |
| `SCRATCH` | Root of all outputs; results go to `$SCRATCH/delensalotrecs/cmbs4_idealized[_test]/` | required |
| `OMP_NUM_THREADS` | Threads for spherical-harmonic transforms and lensing | 8 |
| `DELENSALOT_PARFILE_TEST` | `1` = small test configuration (nside 512, CMB ℓ ≤ 1000, L ≤ 1500) | `0` |

### Run

Quick test (a few minutes on a laptop):

```bash
export SCRATCH=$HOME/scratch
export DELENSALOT_PARFILE_TEST=1
python3 cmbs4wide_idealized.py -k p_p -itmax 2 -imin 0 -imax 0
```

Full configuration, five iterations on simulations 0 to 9:

```bash
export SCRATCH=$HOME/scratch
python3 cmbs4wide_idealized.py -k p_p -itmax 5 -imin 0 -imax 9
```

With MPI, simulations are distributed over the tasks:

```bash
srun -n 10 python3 cmbs4wide_idealized.py -k p_p -itmax 5 -imin 0 -imax 9
```

| Option | Meaning | Default |
| --- | --- | --- |
| `-k` | Estimator: `p_p` (EE + EB, polarization) or `p_eb` (EB only) | `p_p` |
| `-itmax` | Last MAP iteration to compute (0 = QE starting point only) | `-1` (nothing) |
| `-imin`, `-imax` | Range of simulation indices | `-1` |
| `-tol` | CG tolerance, as −log₁₀ | `5` |
| `-v` | Version string appended to the output folder, to compare variants; `noMF` switches off the QE mean field | `''` |

Runs resume: iterations already on disk are skipped.

### Output

For each simulation, `$SCRATCH/delensalotrecs/cmbs4_idealized/p_p_sim0000/` holds

- `phi_plm_it000.npy`: the Wiener-filtered, normalized QE (starting point)
- `hessian/`, `wflms/`, `history_increment.txt`: iteration state (BFGS updates, Wiener-filtered E-modes, step history)

The sims and QE libraries are cached next to it (`cmbs/`, `ivfs/`, `qlms_dd/`, ...).

### Reading the results

```python
import runpy
from delensalot.core.iterator.statics import rec

par = runpy.run_path('cmbs4wide_idealized.py', run_name='parfile')   # loads the setup, does not run iterations
lib_dir = par['libdir_iterators']('p_p', 0, '')                     # simulation 0

print(rec.maxiterdone(lib_dir))                  # last completed iteration
plm_QE, plm_MAP = rec.load_plms(lib_dir, [0, rec.maxiterdone(lib_dir)])   # lensing potential alms
elm_wf = rec.load_elm(lib_dir, rec.maxiterdone(lib_dir) - 1)             # Wiener-filtered E-modes (stored for iterations 0 to itmax - 1)

plm_input = par['sims_len'].get_sim_plm(0)       # input lensing potential of the simulation
```

`plm_*` are healpy-ordered alms of the lensing potential φ to L = `lmax_qlm`; κ = ½ L(L+1) φ.

### Plotting the result

```bash
python3 plot_result.py cmbs4wide_idealized.py -k p_p -idx 0 -o cmbs4wide_idealized.png
```

![Lensing reconstruction from cmbs4wide_idealized.py](cmbs4wide_idealized.png)

Left: the lensing power the reconstruction recovers (cross-spectrum with the input simulation) for the
QE and the MAP iterations, against the input power. Right: the correlation coefficient
ρ_L = C_L^{φ̂φ} / (C_L^{φ̂φ̂} C_L^{φφ})^{1/2} with the input. MAP correlates better with the input than the QE
at every L; its amplitude converges over the first few iterations.

### Adapting it

- **Experiment:** `beam`, `nlev_t`, `nlev_p`, and the ℓ ranges (`lmin_*`, `lmax_ivf`, `lmax_qlm`, `lmax_unl`) at the top.
- **Your own simulations:** replace `sims` by any plancklens-style library with `get_sim_pmap(idx)` (Q, U maps in µK on the HEALPix grid of `nside`).
- **Fiducial spectra:** `cls_unl`, `cls_len` (CAMB-format files).
- **Step size:** `stepper = steps.nrstep(lmax_qlm, mmax_qlm, val=0.5)`; `val=1` takes full Newton steps.
