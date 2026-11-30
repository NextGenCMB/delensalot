"""unit test: libraries of MAP estimates and of their spectra (delensalot.utility.map_cls).

Runs on fake iterator directories, laid out as cs_iterator writes them: phi_plm_it000.npy and the steps
hessian/rlm_sn_{k}_p.npy, whose sum gives the estimate at later iterations.

    python3 -m unittest tests.test_unit_map_cls
"""
import os
import tempfile
import unittest

import healpy as hp
import numpy as np

from delensalot.utility.map_cls import InputPlms, MapPlms, MapCls, QePlms, ShuffledPlms
from delensalot.utility.utils_hp import Alm

LMAX = 20
NSIMS = 8
ITMAX = 3


def _rand_alm(rng, lmax=LMAX):
    n = Alm.getsize(lmax, lmax)
    alm = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    alm[:lmax + 1] = alm[:lmax + 1].real  # m = 0 modes of a real field
    return alm


def _cut(alm, lmax_in):
    return hp.resize_alm(alm, lmax_in, lmax_in, LMAX, LMAX)


class _FakeRuns:
    """Iterator directories of NSIMS sims, with ITMAX iterations each."""

    def __init__(self, root, rng):
        self.libdir = lambda idx: os.path.join(root, f'p_p_sim{idx:04d}')
        self.plm0, self.steps = {}, {}
        for idx in range(NSIMS):
            os.makedirs(os.path.join(self.libdir(idx), 'hessian'))
            self.plm0[idx] = _rand_alm(rng)
            np.save(os.path.join(self.libdir(idx), 'phi_plm_it000.npy'), self.plm0[idx])
            self.steps[idx] = [_rand_alm(rng) for _ in range(ITMAX)]
            for k, step in enumerate(self.steps[idx]):
                np.save(os.path.join(self.libdir(idx), 'hessian', f'rlm_sn_{k}_p.npy'), step)
                np.save(os.path.join(self.libdir(idx), 'hessian', f'rlm_yn_{k}_p.npy'), _rand_alm(rng))

    def plm(self, idx, itr):
        return self.plm0[idx] + sum(self.steps[idx][:itr])

    def mean(self, sims, itr):
        return np.mean([self.plm(i, itr) for i in sims], axis=0)


class _FakeQlms:
    """Stands in for a plancklens qest library."""

    def __init__(self, qlms):
        self.qlms = qlms

    def hashdict(self):
        return {'fake': 'qlms'}

    def get_sim_qlm(self, k, idx):
        return self.qlms[idx].copy()

    def get_sim_qlm_mf(self, k, mc_sims):
        return np.mean([self.qlms[i] for i in mc_sims], axis=0)


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = lambda name: os.path.join(tmp.name, name)
        self.rng = np.random.default_rng(1)
        self.runs = _FakeRuns(self.dir('iterators'), self.rng)


class TestMapPlms(_Base):
    def setUp(self):
        super().setUp()
        self.plms = MapPlms(self.runs.libdir, LMAX, lib_dir=self.dir('plms'))

    def test_estimates_are_rebuilt_then_cached(self):
        for itr in range(ITMAX + 1):
            np.testing.assert_allclose(self.plms.get_sim_plm(2, itr), self.runs.plm(2, itr))
        self.assertTrue(os.path.exists(os.path.join(self.runs.libdir(2), f'phi_plm_it{ITMAX:03d}.npy')))
        # once written, phi_plm_itXXX.npy is what is read
        np.save(os.path.join(self.runs.libdir(2), 'phi_plm_it001.npy'), np.zeros_like(self.runs.plm0[2]))
        self.assertFalse(np.any(self.plms.get_sim_plm(2, 1)))

    def test_missing_estimates_raise(self):
        with self.assertRaises(FileNotFoundError):
            self.plms.get_sim_plm(0, ITMAX + 1)
        with self.assertRaises(FileNotFoundError):
            self.plms.get_sim_plm(NSIMS, 0)
        self.assertFalse(os.path.exists(self.runs.libdir(NSIMS)))  # no directory created on the way

    def test_iterations_done(self):
        self.assertEqual(self.plms.maxiterdone(0), ITMAX)
        self.assertTrue(self.plms.is_iter_done(0, ITMAX))
        self.assertFalse(self.plms.is_iter_done(0, ITMAX + 1))
        np.testing.assert_array_equal(self.plms.sims_done(ITMAX, range(NSIMS + 2)), np.arange(NSIMS))

    def test_mean_field(self):
        np.testing.assert_allclose(self.plms.get_sim_plm_mf(2, range(NSIMS)), self.runs.mean(range(NSIMS), 2))
        np.testing.assert_allclose(self.plms.get_sim_plm_mf(2, range(NSIMS), exclude=[3, 5]),
                                   self.runs.mean([0, 1, 2, 4, 6, 7], 2))
        np.testing.assert_allclose(self.plms.get_sim_plm_mf(2, [1, 3], exclude=[99]), self.runs.mean([1, 3], 2))
        self.assertFalse(np.any(self.plms.get_sim_plm_mf(2, [])))
        self.assertFalse(np.any(self.plms.get_sim_plm_mf(2, [4], exclude=[4])))
        cached = [f for f in os.listdir(self.dir('plms')) if f.startswith('plm_mf')]
        self.assertEqual(len(cached), 3)  # one file per set of mean-field sims, whatever is left out

    def test_clear_hessian(self):
        self.plms.clear_hessian(4, ITMAX)
        self.assertEqual(os.listdir(os.path.join(self.runs.libdir(4), 'hessian')), [])
        np.testing.assert_allclose(self.plms.get_sim_plm(4, ITMAX), self.runs.plm(4, ITMAX))
        with self.assertRaises(FileNotFoundError):  # iteration 1 was not written before clearing
            self.plms.get_sim_plm(4, 1)


class TestOtherLibraries(_Base):
    def setUp(self):
        super().setUp()
        self.plms = MapPlms(self.runs.libdir, LMAX)

    def test_input(self):
        inputs_full = {i: _rand_alm(self.rng, LMAX + 10) for i in range(NSIMS)}
        inputs = InputPlms(lambda i: inputs_full[i], LMAX, lib_dir=self.dir('inputs'))
        np.testing.assert_allclose(inputs.get_sim_plm(3), _cut(inputs_full[3], LMAX + 10))
        np.testing.assert_allclose(inputs.get_sim_plm(3, 7), _cut(inputs_full[3], LMAX + 10))  # cached
        self.assertFalse(np.any(inputs.get_sim_plm_mf(0, range(NSIMS), exclude=[3])))
        with self.assertRaises(ValueError):  # other inputs, same lib_dir
            InputPlms(lambda i: 2 * inputs_full[i], LMAX, lib_dir=self.dir('inputs'))

    def test_quadratic_estimates(self):
        qlms = {i: _rand_alm(self.rng, LMAX + 5) for i in range(NSIMS)}
        qe = QePlms(_FakeQlms(qlms), 'p_p', LMAX)
        np.testing.assert_allclose(qe.get_sim_plm(4), _cut(qlms[4], LMAX + 5))
        np.testing.assert_allclose(qe.get_sim_plm_mf(0, range(NSIMS), exclude=[4]),
                                   np.mean([_cut(qlms[i], LMAX + 5) for i in range(NSIMS) if i != 4], axis=0))

    def test_shuffled(self):
        shuffled = ShuffledPlms(self.plms, lambda i: (i + 1) % NSIMS)
        np.testing.assert_allclose(shuffled.get_sim_plm(2, 1), self.runs.plm(3, 1))
        np.testing.assert_allclose(shuffled.get_sim_plm_mf(1, range(NSIMS), exclude=[2]),
                                   self.runs.mean([i for i in range(NSIMS) if i != 3], 1))


class TestMapCls(_Base):
    def setUp(self):
        super().setUp()
        self.plms = MapPlms(self.runs.libdir, LMAX)
        self.inputs_full = {i: _rand_alm(self.rng, LMAX + 10) for i in range(NSIMS)}
        self.inputs = InputPlms(lambda i: self.inputs_full[i], LMAX)

    def test_auto_spectrum(self):
        cls_lib = MapCls(self.dir('cls'), self.plms, self.plms, mc_sims_mf=np.arange(NSIMS), fsky=0.5)
        idx, itr = 3, 2
        # leg A: mean field of sims 0, 2, 4, 6; leg B: of sims 1, 5, 7 (sim 3 itself is left out)
        a = self.runs.plm(idx, itr) - self.runs.mean([0, 2, 4, 6], itr)
        b = self.runs.plm(idx, itr) - self.runs.mean([1, 5, 7], itr)
        np.testing.assert_allclose(cls_lib.get_sim_cl(idx, itr), hp.alm2cl(a, b) / 0.5)
        self.assertTrue(os.path.exists(os.path.join(self.dir('cls'), 'cl_it002_sim0003.npy')))
        np.testing.assert_allclose(cls_lib.get_sim_cl(idx, itr, lmax=10), hp.alm2cl(a, b)[:11] / 0.5)

    def test_cross_with_input_and_stats(self):
        cls_lib = MapCls(self.dir('cls_in'), self.plms, self.inputs, mc_sims_mf=np.arange(NSIMS), split_mf=False)
        idx, itr = 5, ITMAX
        a = self.runs.plm(idx, itr) - self.runs.mean([i for i in range(NSIMS) if i != idx], itr)
        b = _cut(self.inputs_full[idx], LMAX + 10)
        np.testing.assert_allclose(cls_lib.get_sim_cl(idx, itr), hp.alm2cl(a, b))
        stats = cls_lib.get_sim_stats_cl(itr, range(NSIMS))
        self.assertEqual(stats.N, NSIMS)
        np.testing.assert_allclose(stats.mean(), np.mean([cls_lib.get_sim_cl(i, itr) for i in range(NSIMS)], axis=0))

    def test_settings_are_checked(self):
        lib_dir = self.dir('cls_check')
        MapCls(lib_dir, self.plms, self.plms, mc_sims_mf=np.arange(NSIMS))
        MapCls(lib_dir, self.plms, self.plms, mc_sims_mf=np.arange(NSIMS), fsky=0.3)  # fsky is not cached
        with self.assertRaises(ValueError):
            MapCls(lib_dir, self.plms, self.plms, mc_sims_mf=np.arange(NSIMS - 2))
        with self.assertRaises(ValueError):
            MapCls(lib_dir, self.plms, self.inputs, mc_sims_mf=np.arange(NSIMS))


if __name__ == "__main__":
    unittest.main()
