"""unit test: loading and normalising the RDN0 computed by rdn0_cs (delensalot.biases.rdn0_lib).

Runs on fake rdn0_cs outputs in a temporary directory; the rdn0_cs computations are mocked.

    python3 -m unittest tests.test_unit_rdn0_lib
"""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from delensalot.biases import rdn0_cs
from delensalot.biases.rdn0_lib import MapRdn0, QeRdn0, effective_response

LMAX = 30
_ls = np.arange(LMAX + 1, dtype=float)
TO_PHI = 0.25 * _ls ** 2 * (_ls + 1) ** 2 * 1e7  # rdn0_cs stores the spectra divided by this


def _write_dsss(fn, ds, ss):
    """Writes a file as rdn0_cs.export_dsss does: ds, ss, their errors (in file units), numbers of sims."""
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    inv = np.zeros_like(TO_PHI)
    inv[1:] = 1. / TO_PHI[1:]
    n = np.full(LMAX + 1, 96)
    np.savetxt(fn, np.array([ds * inv, ss * inv, 0.1 * ds * inv, 0.1 * ss * inv, n, n]).T)


class TestMapRdn0(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(rdn0_cs, 'output_dir', tmp.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        rng = np.random.default_rng(2)
        self.mcs = np.arange(16)
        self.rdn0 = MapRdn0('p_p', 'suffix', 'v1', mcs=self.mcs, Nroll=4, rdn0tol=6.)
        self.terms = {}
        for idx in (0, 1, 3):
            ds, ss = rng.uniform(1, 2, LMAX + 1), rng.uniform(0.5, 1, LMAX + 1)
            ds[0] = ss[0] = 0.  # not stored by rdn0_cs
            self.terms[idx] = ds, ss
            _write_dsss(self.rdn0.fn(idx, 10), ds, ss)

    def test_file_name(self):
        fn = self.rdn0.fn(3, 10)
        self.assertIn(os.path.join('suffix', 'v1', 'p_p_sim_0003'), fn)
        self.assertTrue(os.path.basename(fn).startswith('cls_dsss_it10_Nroll4_rdn0tol6.0_'))

    def test_rdn0(self):
        rdn0, ds, ss = self.rdn0.get_sim_rdn0(3, 10)
        np.testing.assert_allclose(ds, self.terms[3][0])
        np.testing.assert_allclose(ss, self.terms[3][1])
        np.testing.assert_allclose(rdn0, 4 * self.terms[3][0] - 2 * self.terms[3][1])
        np.testing.assert_array_equal(self.rdn0.sims_done(10, range(5)), [0, 1, 3])
        np.testing.assert_allclose(self.rdn0.get_mean_rdn0(10, [0, 1]),
                                   np.mean([4 * self.terms[i][0] - 2 * self.terms[i][1] for i in (0, 1)], axis=0))

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            self.rdn0.get_sim_rdn0(2, 10)

    def test_missing_file_is_written_from_rdn0_cs_spectra(self):
        rdn0 = MapRdn0('p_p', 'suffix', 'v1', mcs=self.mcs, Nroll=4, rdn0tol=6.,
                       libdir_iterators=lambda idx: f'/iterators/sim{idx}')
        ds, ss = self.terms[3]
        export = lambda itr, qe_key, libdir, suffix, datidx, *args: _write_dsss(rdn0.fn(datidx, itr), ds, ss)
        with mock.patch.object(rdn0_cs, 'export_dsss', side_effect=export) as m:
            np.testing.assert_allclose(rdn0.get_sim_rdn0(2, 10)[0], 4 * ds - 2 * ss)
        args = m.call_args.args
        self.assertEqual(args[:6], (10, 'p_p', '/iterators/sim2', 'suffix', 2, 'v1'))
        self.assertEqual(args[6], rdn0_cs._ss_dict(self.mcs, 4))
        np.testing.assert_array_equal(args[7], self.mcs)
        self.assertEqual(args[8:], (4, 6.))  # Nroll and rdn0tol


class TestQeRdn0(unittest.TestCase):
    def test_units_and_mcn1(self):
        rng = np.random.default_rng(3)
        rdn0, ds, ss, mcn0, ss_n1 = (rng.uniform(1, 2, LMAX + 1) for _ in range(5))
        qe = QeRdn0(param=object(), qe_key='p_p', Ndatasims=4, Nmcsims=8, Nroll=2, version='v')
        with mock.patch.object(rdn0_cs, 'get_rdn0_qe', return_value=(rdn0, ds, ss)) as m_rdn0, \
                mock.patch.object(rdn0_cs, 'get_mcn0_qe', return_value=mcn0), \
                mock.patch.object(rdn0_cs, 'get_mcn1_qe', return_value=ss_n1):
            for got, expected in zip(qe.get_sim_rdn0(2), (rdn0, ds, ss)):
                np.testing.assert_allclose(got, expected * TO_PHI)
            self.assertEqual(m_rdn0.call_args.args[1:], (2, 'p_p', 4, 8, 2))
            self.assertEqual(m_rdn0.call_args.kwargs, {'version': 'v'})
            np.testing.assert_allclose(qe.get_mcn0(), mcn0 * TO_PHI)
            np.testing.assert_allclose(qe.get_mcn1(), 2 * (ss_n1 - ss) * TO_PHI)


class TestEffectiveResponse(unittest.TestCase):
    def test_ratio_to_fiducial(self):
        r_fid = 1. + _ls ** 2
        rdn0 = 0.5 * 1.2 * r_fid  # fsky 0.5, response 20% above the fiducial one
        r_eff = effective_response(rdn0, r_fid, fsky=0.5, lmin=5, lmax=25)
        np.testing.assert_allclose(r_eff[5:26], 1.2 * r_fid[5:26])
        np.testing.assert_allclose(r_eff[:5], r_fid[:5])
        np.testing.assert_allclose(r_eff[26:], r_fid[26:])
        np.testing.assert_allclose(effective_response(rdn0, r_fid, fsky=0.5, spline=False), 1.2 * r_fid)


if __name__ == "__main__":
    unittest.main()
