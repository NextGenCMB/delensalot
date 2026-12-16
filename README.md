![delensalot logo](res/delensalot_banner.png)

[![Install](https://github.com/NextGenCMB/delensalot/actions/workflows/install.yaml/badge.svg)](https://github.com/NextGenCMB/delensalot/actions/workflows/install.yaml)
[![Integration filter](https://github.com/NextGenCMB/delensalot/actions/workflows/integration_filter.yaml/badge.svg)](https://github.com/NextGenCMB/delensalot/actions/workflows/integration_filter.yaml)
[![Integration tutorial](https://github.com/NextGenCMB/delensalot/actions/workflows/integration_tutorial.yaml/badge.svg)](https://github.com/NextGenCMB/delensalot/actions/workflows/integration_tutorial.yaml)
[![Documentation Status](https://readthedocs.org/projects/delensalot/badge/?version=latest)](https://delensalot.readthedocs.io/en/latest/?badge=latest)
[![arXiv](https://img.shields.io/badge/arXiv-2310.06729-b31b1b)](https://arxiv.org/abs/2310.06729)
[![arXiv](https://img.shields.io/badge/arXiv-2611.03761-b31b1b)](https://arxiv.org/abs/2611.03761)

# delensalot

**Curved-sky maximum a posteriori (MAP) reconstruction of CMB lensing and other secondaries, and delensing.**

Every CMB photon reaching us has been nudged around by the large-scale structure along its way. delensalot finds out by how much, and undoes it. It reconstructs the lensing potential from CMB maps, first with the quadratic estimator (QE) and then iteratively, by finding the maximum of the lensing posterior (MAP). Where the QE stops at the lensing B-modes, MAP removes them as it goes, and keeps going. With it you get

- **lensing maps** (gradient and curl) that are close to optimal for deep polarization surveys,
- **joint reconstruction** of several secondaries at once: lensing gradient, lensing curl and anisotropic cosmic birefringence, each delensed by the others,
- **lensing B-mode templates and delensed spectra**, the ingredient for primordial B-mode (r) searches,
- **iterative bias calculations** (N0, N1 of the iterated estimator) for forecasts,

all on the full curved sky, with the heavy lifting done by [lenspyx](https://github.com/carronj/lenspyx) and [DUCC](https://github.com/mreineck/ducc).

The duck in the banner is our knight: a magnifying glass to find the lenses, a sword to take them out.

![noise comparison](res/deflection_noisescan.jpg)


# Installation

delensalot needs [plancklens](https://github.com/carronj/plancklens) (for the QE, on its `plancklensdev` branch) and [lenspyx](https://github.com/carronj/lenspyx). Install them from GitHub first, then delensalot itself:

```bash
git clone https://github.com/carronj/plancklens.git && cd plancklens && git checkout plancklensdev && pip install -e . && cd ..
git clone https://github.com/carronj/lenspyx.git    && cd lenspyx    && pip install -e . && cd ..
git clone https://github.com/NextGenCMB/delensalot.git && cd delensalot
pip install -r requirements.txt
pip install -e .
```

The `plancklensdev` branch gives delensalot control over plancklens' MPI handling.

### A Jupyter kernel for the tutorials

The tutorials are notebooks. In a fresh environment (venv or conda) with delensalot installed:

```bash
pip install jupyter ipykernel
python -m ipykernel install --user --name=delensalot
```

and pick the `delensalot` kernel in Jupyter.

### Installation troubles

- **`attrs`**: errors around the metamodel usually mean `attr` (a different package) is installed instead of, or next to, `attrs`. Install and upgrade `attrs`.
- **`ducc0`**: a dtype mismatch inside lenspyx's response or remapping code points to a `ducc0` version lenspyx does not support yet. `requirements.txt` pins a version that works.
- **`astropy`**: errors coming from DUCC through healpy often go away with an up-to-date `astropy`.
- **plancklens without a Fortran compiler**: plancklens' optional Fortran extensions need `gfortran`. delensalot only uses the pure-Python parts, so a failed Fortran build is not a problem as long as plancklens is importable.


# First steps

Start with the notebooks in [`first_steps/notebooks/`](first_steps/notebooks/). Each one runs in a few minutes on a laptop and caches its results under `$SCRATCH`.

| notebook | what you get |
|---|---|
| `01_lensing_fullsky` | a full-sky polarization simulation, QE and MAP lensing reconstruction, the lensing B-mode template and the residual lensing amplitude A_lens per iteration, and how to access every intermediate product |
| `03_joint_lensing_birefringence` | joint QE and MAP reconstruction of lensing gradient, lensing curl and anisotropic birefringence, and delensing *and* de-rotating the B-modes |
| `02_forecast` | *coming soon*: iterative N0/N1, delensed B-mode spectra and A_lens as a function of noise level |

Each notebook comes with its configuration file next to it. Change the noise level, beam or band there, and the results land in their own folder.


# Usage

There are two ways to run delensalot.

### Configuration files (recommended)

A configuration file describes the whole analysis: data, noise model, estimator, QE and MAP settings. Everything you don't set is taken from a default in [`delensalot/config/default/`](delensalot/config/default/). See the configuration files of the tutorials for annotated examples.

Interactively, e.g. in a notebook:

```python
from delensalot.run import run

runner = run(config_fn='conf.py', job_id='MAP_lensrec')
runner.run()                  # simulation (if any), QE, MAP iterations
ana = runner.collect_model()  # access to data, estimates, templates, ...
```

From the command line, and with MPI across simulations:

```bash
python delensalot/run.py -r conf.py
srun -n <ntasks> python delensalot/run.py -r conf.py
```

Your own data enter through the configuration file as well: observed maps or alms, a mask, and inverse-noise-variance maps.

### Parameter files

The original, lower-level interface: a Python script that sets up the iterator directly. [`first_steps/parameter_files/`](first_steps/parameter_files/) has a ready-to-run example on idealized full-sky Gaussian simulations, with its own README.

### What runs where

| | configuration files | parameter files |
|---|---|---|
| polarization, full sky | ✓ | ✓ |
| polarization, masked sky | ✓ | ✓ |
| temperature, minimum variance (T+P) | experimental | ✓ |
| overlapping B-mode deprojection (OBD) | — | ✓ |
| joint lensing + birefringence | ✓ | — |


# Tests

Unit and integration tests live in [`tests/`](tests/). [`tests/compare_routes.ipynb`](tests/compare_routes.ipynb) reconstructs the same data with both interfaces and compares them stage by stage: data, QE, Wiener filter, gradients, curvature and every MAP iteration.


# Citing

If delensalot helps your work, please cite

- S. Belkner, J. Carron, L. Legrand, et al., *CMB-S4: Iterative internal delensing and r constraints*, [ApJ (2024)](https://iopscience.iop.org/article/10.3847/1538-4357/ad2351), [arXiv:2310.06729](https://arxiv.org/abs/2310.06729)

and for joint reconstruction of lensing and birefringence

- S. Belkner, J. Carron, *De-lensing cosmic birefringence with joint reconstruction*, [arXiv:2611.03761](https://arxiv.org/abs/2611.03761)


# Dependencies

- [plancklens](https://github.com/carronj/plancklens): quadratic estimators and their responses
- [lenspyx](https://github.com/carronj/lenspyx): curved-sky lensing and spherical harmonic transforms
- [DUCC](https://github.com/mreineck/ducc): the transforms underneath


# Contributing

Questions, bug reports and pull requests are very welcome. Please open issues and pull requests against `main`.


# Papers using delensalot

- S. Belkner, J. Carron, *De-lensing cosmic birefringence with joint reconstruction* (2026), [arXiv:2611.03761](https://arxiv.org/abs/2611.03761)
- L. Legrand, B. Sherwin, A. Challinor, J. Carron, G. S. Farren, *An iterative CMB lensing estimator minimizing instrumental noise bias*, [Phys. Rev. D (2025)](https://doi.org/10.1103/8kt3-d8z6), [arXiv:2506.20667](https://arxiv.org/abs/2506.20667)
- O. Darwish, S. Belkner, L. Legrand, J. Carron, G. Fabbian, *Non-Gaussian deflections in iterative optimal CMB lensing reconstruction*, [Phys. Rev. D (2024)](https://doi.org/10.1103/PhysRevD.110.103520), [arXiv:2407.00228](https://arxiv.org/abs/2407.00228)
- S. Belkner, J. Carron, L. Legrand, et al., *CMB-S4: Iterative internal delensing and r constraints*, [ApJ (2024)](https://iopscience.iop.org/article/10.3847/1538-4357/ad2351), [arXiv:2310.06729](https://arxiv.org/abs/2310.06729)
- L. Legrand, J. Carron, *Robust and efficient CMB lensing power spectrum from polarization surveys* (2023), [arXiv:2304.02584](https://arxiv.org/abs/2304.02584)
- L. Legrand, J. Carron, *Lensing power spectrum of the Cosmic Microwave Background with deep polarization experiments*, [Phys. Rev. D (2022)](https://doi.org/10.1103/PhysRevD.105.123519), [arXiv:2112.05764](https://arxiv.org/abs/2112.05764)
- O. Darwish, *Optimal joint reconstruction from CMB observations: Application to cosmic birefringence, patchy reionization, and CMB lensing*, [Phys. Rev. D (2025)](https://doi.org/10.1103/tsff-hz9m), [arXiv:2503.03682](https://arxiv.org/abs/2503.03682)

Used delensalot in a paper? Let us know, and we add it here.
