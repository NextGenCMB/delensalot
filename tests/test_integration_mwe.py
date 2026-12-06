"""
Integration smoke test: the full config-route pipeline (simulation, QE, MAP) on the full sky.

Tuned for CI speed: high noise, low resolution, 2 MAP iterations, loose CG tolerance. Runs with two bands
(unlensed band above the data band), so it also covers the band handling of the lensing operator.

Passes if every job completes, all outputs are finite, the QE correlates with the input lensing potential,
and MAP neither loses nor blows up the large-scale lensing power.

Run with:
    python -m unittest tests/test_integration_mwe.py -v
"""

import os
import shutil
import tempfile
import unittest

import numpy as np

_TMP = tempfile.mkdtemp(prefix='delensalot_ci_')
os.environ['SCRATCH'] = _TMP          # before importing delensalot: simulations and results go here

from delensalot.run import run
from delensalot.core.MAP.context import get_computation_context
from delensalot.utility.utils_hp import Alm, alm2cl, alm_copy, almxfl

# CI-friendly parameters: fast but still exercises the full pipeline
LSKY, LPRI = 1000, 1500   # data band, unlensed band (two bands)
LLENS = LSKY              # lensing multipoles reconstructed
LDRAW = LPRI + 500        # simulations drawn up to here
NSIDE = 1024
NLEV_P = 10.0             # muK-arcmin: high noise, fast CG convergence
BEAM = 5.0                # arcmin
ITMAX = 2
CG_TOL = 1e-3
IDX = 0

CONF = f"""import numpy as np
from delensalot.config.metamodel.delensalot_mm import *
from delensalot.utility.utils_hp import gauss_beam
GEOM_SIM = ('thingauss', {{'lmax': {LDRAW + 500}, 'smax': 3}})
delensalot_model = DELENSALOT_Model(
    defaults_to = 'default_jointrec',
    job = DELENSALOT_Job(jobs = ["generate_sim", "QE_lensrec", "MAP_lensrec"]),
    analysis = DELENSALOT_Analysis(
        TEMP_suffix = 'ci_mwe', estimator_key = 'p_p', idxs = np.arange(1), idxs_mf = np.array([]),
        beam_FWHM = {BEAM}, lm_max_sky = ({LSKY}, {LSKY}), lm_max_pri = ({LPRI}, {LPRI}), LM_max = ({LLENS}, {LLENS}),
        Lmin = {{'p': 2}}, lmin_teb = (30, 30, 30), transfer_has_pixwindow = False, operator_order = ['lensing'],
    ),
    data_source = DELENSALOT_DataSource(
        flavour = 'pri',
        CMB_info = {{'lm_max': ({LDRAW}, {LDRAW}), 'lm_max_sky': ({LSKY}, {LSKY})}},
        sec_info = {{'lensing': {{'component': ['p'], 'LM_max': ({LDRAW}, {LDRAW}), 'geominfo': GEOM_SIM}}}},
        obs_info = {{'noise_info': {{'nlev': {{'P': {NLEV_P}, 'T': {NLEV_P} / np.sqrt(2)}}, 'lm_max': ({LSKY}, {LSKY}),
                                   'geominfo': ('healpix', {{'nside': {NSIDE}}})}},
                    'transfunction': gauss_beam({BEAM} / 180 / 60 * np.pi, lmax={LSKY}), 'transfunction_label': 'gauss{BEAM:g}'}},
        operator_info = {{'lensing': {{'lm_max': ({LDRAW}, {LDRAW}), 'LM_max': ({LDRAW}, {LDRAW}), 'lm_max_obs': ({LSKY}, {LSKY}),
                                     'geominfo': GEOM_SIM, 'epsilon': 1e-7}}}},
        operator_order = ['lensing'],
    ),
    noisemodel = DELENSALOT_Noisemodel(nlev = {{'P': {NLEV_P}, 'T': {NLEV_P} / np.sqrt(2)}}, geominfo = ('healpix', {{'nside': {NSIDE}}})),
    qerec = DELENSALOT_QErec(tasks = ["calc_fields"], filtering_type = 'isotropic', cg_tol = {CG_TOL}, subtract_QE_meanfield = False),
    maprec = DELENSALOT_MAPrec(tasks = ["calc_fields"], filtering_type = 'anisotropic', itmax = {ITMAX}, cg_tol = {CG_TOL},
                               use_QE_for_lowL = False, use_QE_starting_point = True),
)
"""
CONF_FN = os.path.join(_TMP, 'conf_ci_mwe.py')
with open(CONF_FN, 'w') as f:
    f.write(CONF)


def tearDownModule():
    shutil.rmtree(_TMP, ignore_errors=True)


def _run(job_id):
    runner = run(config_fn=CONF_FN, job_id=job_id, verbose=False)
    runner.run()
    ana = runner.collect_model()
    ctx, _ = get_computation_context()
    ctx.set(idx=IDX, idx2=IDX)
    return ana


def _kappa(ana, it):
    k = np.asarray(ana.get_est(IDX, it=it, secondary='lensing', component='p', scale='k'), dtype=complex)
    return alm_copy(k.reshape(-1, k.shape[-1])[0], None, LLENS, LLENS)


def _kappa_in(ana):
    L = np.arange(LLENS + 1.)
    plm = alm_copy(ana.data_container.get_sim_sec(IDX, 'alm', secondary='lensing', component='p'), None, LLENS, LLENS)
    return almxfl(plm, 0.5 * L * (L + 1), LLENS, False)


def _rho(a, b, lo, hi):
    """correlation coefficient of two alms over lo <= L < hi"""
    cab, caa, cbb = (alm2cl(x, y, LLENS, LLENS, LLENS)[lo:hi].sum() for x, y in ((a, b), (a, a), (b, b)))
    return cab / np.sqrt(caa * cbb)


class MWE(unittest.TestCase):
    """Minimal working example: simulation -> QE -> MAP on the full sky, low resolution, high noise."""

    def test_01_generate_sim(self):
        ana = _run('generate_sim')
        dc = getattr(ana, 'data_container', ana)          # the generate_sim job returns the data container itself
        obs = dc.get_sim_obs(IDX, 'alm', 'polarization', 0)
        for field, alm in zip(['E', 'B'], obs):
            cl = alm2cl(alm, alm, LSKY, LSKY, LSKY)
            self.assertTrue(np.all(np.isfinite(cl)), f"observed {field} Cl contains non-finite values")
            self.assertGreater(np.sum(cl), 0, f"observed {field} Cl is all zeros")

    def test_02_qe_reconstruction(self):
        ana = _run('QE_lensrec')
        k_qe, k_in = _kappa(ana, 0), _kappa_in(ana)
        cl = alm2cl(k_qe, k_qe, LLENS, LLENS, LLENS)
        self.assertTrue(np.all(np.isfinite(cl)), "QE kappa Cl contains non-finite values")
        self.assertGreater(np.mean(cl[2:100]), 0, "QE kappa Cl is zero at low L")
        rho = _rho(k_qe, k_in, 10, 200)
        self.assertGreater(rho, 0.3, f"QE x input correlation {rho:.2f} over 10 <= L < 200 is suspiciously low")

    def test_03_map_reconstruction(self):
        ana = _run('MAP_lensrec')
        self.assertEqual(ana.MAP_minimizer.maxiterdone(), ITMAX, "not all MAP iterations were done")
        k_qe, k_map, k_in = _kappa(ana, 0), _kappa(ana, ITMAX), _kappa_in(ana)
        cl_qe, cl_map = (alm2cl(k, k, LLENS, LLENS, LLENS) for k in (k_qe, k_map))
        self.assertTrue(np.all(np.isfinite(cl_map)), "MAP kappa Cl contains non-finite values")
        # MAP and QE should have similar power on large scales, within a factor of 3
        ratio = np.mean(cl_map[2:100]) / np.mean(cl_qe[2:100])
        self.assertGreater(ratio, 0.3, f"MAP/QE power ratio {ratio:.3f} suspiciously low")
        self.assertLess(ratio, 3.0, f"MAP/QE power ratio {ratio:.3f} suspiciously high")
        # and should not correlate worse with the input than the QE
        rho_qe, rho_map = _rho(k_qe, k_in, 10, 200), _rho(k_map, k_in, 10, 200)
        self.assertGreater(rho_map, rho_qe - 0.05, f"MAP x input correlation {rho_map:.2f} below the QE's {rho_qe:.2f}")


if __name__ == '__main__':
    unittest.main()
