"""unit test: iterative biases (delensalot.biases.iterative_biases) against plancklens.

iterative_biases extends plancklens.n0s.get_N0_iter with N1 inside the iterations. With N1
switched off, the delensed spectra and N0s at every iteration must match plancklens to
numerical precision, with and without imperfect E-mode knowledge in the delensing template.

E.g.,
    python3 -m unittest test_unit_iterbiases
"""
import contextlib
import io
import os
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np

import plancklens
from plancklens import n0s, utils as pl_utils

from delensalot.biases import iterative_biases as ib

NLEV_T = 1.0
NLEV_P = np.sqrt(2.0)
BEAM_FWHM = 1.0
LMIN_IVF = 10
LMAX_IVF = 1500
LMAX_QLM = 2 * LMAX_IVF  # get_N0_iter caps lmax_qlm at 2 * lmax_ivf
ITERMAX = 3
RTOL = 1e-6


def _zero_n1(qe_key, fals, cls_w, cls_f, cl_pp, lmax_qlm, *args, **kwargs):
    return np.zeros(lmax_qlm + 1)


@mock.patch.object(ib, "compute_n1", _zero_n1)  # N1 is what iterbiases adds on top of plancklens
class VsPlancklens(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        path = os.path.join(os.path.dirname(plancklens.__file__), "data", "cls",
                            "FFP10_wdipole_lenspotentialCls.dat")
        cls.cls_unl = pl_utils.camb_clfile(path)

    @staticmethod
    def _noise(scale=1.0):
        noise = ib.build_noise_cls(NLEV_T, NLEV_P, BEAM_FWHM, LMAX_IVF, LMIN_IVF, LMIN_IVF, LMIN_IVF)
        return {k: scale * v for k, v in noise.items()}

    def _check(self, qe_key, noise_dat_scale=1.0, filter_E=False):
        noise_fid, noise_dat = self._noise(), self._noise(noise_dat_scale)
        ours_fid, ours_true = ib.compute_delensed_cls(
            qe_key, ITERMAX, self.cls_unl, self.cls_unl, noise_fid, noise_dat,
            LMIN_IVF, LMAX_IVF, LMAX_QLM, include_n1=False, include_E_noise=filter_E,
        )
        ref_n0s, _, ref_fid, ref_true = n0s.get_N0_iter(
            qe_key, NLEV_T, NLEV_P, BEAM_FWHM, self.cls_unl, LMIN_IVF, LMAX_IVF, ITERMAX,
            lmax_qlm=LMAX_QLM, ret_delcls=True, datnoise_cls=noise_dat, filter_E=filter_E,
        )
        sl = slice(2, LMAX_IVF + 1)
        # With filter_E, plancklens returns the resolved lensing power rho^2 Cpp as 'pp' (its cldd is
        # rescaled in place), whereas iterative_biases returns the residual (1 - rho^2) Cpp, as without
        # filter_E. The residual is what N1 needs, so 'pp' is not compared in that case.
        keys = ["tt", "ee", "bb", "te"] + ([] if filter_E else ["pp"])
        for it in range(ITERMAX + 1):
            for ours, ref in [(ours_fid, ref_fid), (ours_true, ref_true)]:
                for k in keys:
                    np.testing.assert_allclose(ours[it][k][sl], ref[it][k][sl], rtol=RTOL,
                                               err_msg=f"delensed cls '{k}' differ at iteration {it}")
            # compute_n0_n1 normalises N0 by the fiducial response, as plancklens' N0s_biased
            N0 = ib.compute_n0_n1(qe_key, ours_fid[it], ours_true[it], noise_fid, noise_dat,
                                  LMIN_IVF, LMAX_IVF, LMAX_QLM)[0]
            np.testing.assert_allclose(N0[2:], ref_n0s[it][2:], rtol=RTOL,
                                       err_msg=f"N0 differs at iteration {it}")

    def test_ptt(self):
        self._check("ptt")

    def test_p_p(self):
        self._check("p_p")

    def test_p_p_data_noise(self):
        """Data noise differs from the noise assumed in the filters."""
        self._check("p_p", noise_dat_scale=1.5)

    def test_p_p_E_noise(self):
        """Delensing template built from a Wiener-filtered, noisy E (filter_E in plancklens)."""
        self._check("p_p", noise_dat_scale=1.5, filter_E=True)


@mock.patch.object(ib, "compute_n1", _zero_n1)
class GradClsResponse(unittest.TestCase):
    """use_grad_cls: N0 normalised with gradient-lensed spectra, as plancklens.n0s.get_N0 with cls_len=grad spectra."""

    @classmethod
    def setUpClass(cls):
        path = os.path.join(os.path.dirname(plancklens.__file__), "data", "cls")
        cls.cls_unl = pl_utils.camb_clfile(os.path.join(path, "FFP10_wdipole_lenspotentialCls.dat"))
        cls.cls_grad = pl_utils.camb_clfile(os.path.join(path, "FFP10_wdipole_gradlensedCls.dat"))
        cls.cls_len = ib.compute_lensed_cls(cls.cls_unl)  # as iterative_biases builds them at iteration 0
        cls.cls_len["pp"] = cls.cls_unl["pp"]
        cls.noise = ib.build_noise_cls(NLEV_T, NLEV_P, BEAM_FWHM, LMAX_IVF, LMIN_IVF, LMIN_IVF, LMIN_IVF)

    def _ref(self, qe_key, cls_resp, cls_weight=None):
        return n0s.get_N0(beam_fwhm=BEAM_FWHM, nlev_t=NLEV_T, nlev_p=NLEV_P, lmax_CMB=LMAX_IVF, lmin_CMB=LMIN_IVF,
                          lmax_out=LMAX_QLM, cls_filt=self.cls_len, cls_weight=cls_weight or self.cls_len, cls_sky=self.cls_len,
                          cls_len=cls_resp)[0][qe_key]

    def test_compute_n0_n1_resp_cls(self):
        sl = slice(2, LMAX_QLM + 1)
        for qe_key in ["ptt", "p_p"]:
            args = (qe_key, self.cls_len, self.cls_len, self.noise, self.noise, LMIN_IVF, LMAX_IVF, LMAX_QLM)
            N0_grad = ib.compute_n0_n1(*args, cls_resp_filt=self.cls_grad, cls_resp_dat=self.cls_grad)[0]
            np.testing.assert_allclose(N0_grad[sl], self._ref(qe_key, self.cls_grad)[sl], rtol=RTOL,
                                       err_msg=f"{qe_key} N0 with gradient-spectra response")
            N0_len = ib.compute_n0_n1(*args)[0]
            self.assertGreater(np.max(np.abs(N0_grad[sl] / N0_len[sl] - 1)), 1e-3)  # the response spectra matter

    def test_get_n0_n1_use_grad_cls(self):
        """With CAMB: iteration 0 matches get_N0 with the plancklens FFP10 gradient-lensed spectra."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            itb = ib.IterativeBiases(NLEV_T, NLEV_P, BEAM_FWHM, LMIN_IVF, LMAX_IVF, LMAX_QLM, self.cls_unl,
                                     use_grad_cls=True)
        self.assertFalse([w for w in caught if "use_grad_cls" in str(w.message)])  # FFP10 is CAMB's cosmology
        sl = slice(2, LMAX_QLM + 1)
        for qe_key in ["ptt", "p_p"]:
            N0, _, r_fid, r_true = itb.get_n0_n1(qe_key, 0)
            # CAMB's gradient spectra reproduce the plancklens file to a few 1e-4
            np.testing.assert_allclose(N0[sl], self._ref(qe_key, self.cls_grad)[sl], rtol=1e-3,
                                       err_msg=f"{qe_key} N0 with use_grad_cls")
            np.testing.assert_array_equal(r_fid, r_true)

    def test_grad_cls_in_iterations(self):
        """version 'wG': the delensing efficiency of iteration 1 uses the gradient-normalised N0 of iteration 0."""
        itb = ib.IterativeBiases(NLEV_T, NLEV_P, BEAM_FWHM, LMIN_IVF, LMAX_IVF, LMAX_QLM, self.cls_unl,
                                 use_grad_cls=True, lmax_delens=LMAX_QLM)
        sl = slice(2, LMAX_QLM + 1)
        clpp = self.cls_unl["pp"][sl]
        for version in ["", "wG"]:
            N0_it0 = itb.get_n0_n1("p_p", 0, version=version)[0][sl]  # gradient-normalised in both cases
            res_it1 = itb.get_delensed_cls("p_p", 1, version=version)[1][1]["pp"][sl]
            close = np.allclose(res_it1, clpp * N0_it0 / (clpp + N0_it0), rtol=1e-8, atol=0)
            self.assertEqual(close, version == "wG", f"version {version!r}")
        itb_len = ib.IterativeBiases(NLEV_T, NLEV_P, BEAM_FWHM, LMIN_IVF, LMAX_IVF, LMAX_QLM, self.cls_unl)
        with self.assertRaises(ValueError):
            itb_len.get_n0_n1("p_p", 1, version="wG")

    def test_grad_weights(self):
        """use_grad_weights: iteration 0 matches get_N0 with gradient spectra in the weights and the response."""
        args = (NLEV_T, NLEV_P, BEAM_FWHM, LMIN_IVF, LMAX_IVF, LMAX_QLM, self.cls_unl)
        itb = ib.IterativeBiases(*args, use_grad_cls=True, use_grad_weights=True)
        itb_lenw = ib.IterativeBiases(*args, use_grad_cls=True)
        sl = slice(2, LMAX_QLM + 1)
        for qe_key in ["ptt", "p_p", "p"]:
            for itr, version in [(0, ""), (1, ""), (1, "wG")]:
                N0, _, r_fid, _ = itb.get_n0_n1(qe_key, itr, version=version)
                # same spectra in weights and response, and data matching the filters: optimal QE, N0 = 1 / R
                np.testing.assert_allclose(N0[sl] * r_fid[sl], 1., rtol=1e-5, err_msg=f"{qe_key} it {itr} {version}")
            N0, N0_lenw = itb.get_n0_n1(qe_key, 0)[0], itb_lenw.get_n0_n1(qe_key, 0)[0]
            self.assertTrue(np.all(N0[sl] <= N0_lenw[sl] * (1 + 1e-6)), qe_key)  # optimal weights: lowest N0
            if qe_key != "p":
                ref = self._ref(qe_key, self.cls_grad, cls_weight=self.cls_grad)
                np.testing.assert_allclose(N0[sl], ref[sl], rtol=1e-3, err_msg=qe_key)
        with self.assertRaises(ValueError):
            ib.IterativeBiases(*args, use_grad_weights=True)

    def test_unequal_T_E_cuts(self):
        """'p' with different multipole cuts in T and E: no T-E mixing in the filters outside the common range."""
        for lmins, lmaxs in [((100, 10, 10), (1000, LMAX_IVF, LMAX_IVF)), ((10, 100, 10), (LMAX_IVF, 1000, LMAX_IVF))]:
            noise = ib.build_noise_cls(NLEV_T, NLEV_P, BEAM_FWHM, LMAX_IVF, 1, 1, 1)
            fals = ib.compute_filter_cls("p", self.cls_len, self.cls_len, noise, noise, lmins, lmaxs)[0]
            common = np.zeros(LMAX_IVF + 1, dtype=bool)
            common[max(lmins[:2]):min(lmaxs[:2]) + 1] = True
            self.assertTrue(np.all(fals["te"][~common] == 0.))
            self.assertTrue(np.all(fals["te"][common][:100] != 0.))
            for i, k in enumerate(["tt", "ee"]):
                only = ~common & (np.arange(LMAX_IVF + 1) >= lmins[i]) & (np.arange(LMAX_IVF + 1) <= lmaxs[i])
                tot = self.cls_len[k][:LMAX_IVF + 1] + noise[k]
                np.testing.assert_allclose(fals[k][only], 1. / tot[only], rtol=1e-8, err_msg=k)
            # optimal QE, N0 = 1 / R. Same lmin here: the QE weights drop TE below the largest lmin, which is
            # slightly suboptimal (N0 * R - 1 of a few 1e-4) when the T and E lmins differ
            N0, _, r_fid, _ = ib.compute_n0_n1("p", self.cls_len, self.cls_len, noise, noise, 10, lmaxs, LMAX_QLM,
                                               cls_resp_filt=self.cls_grad, cls_resp_dat=self.cls_grad,
                                               cls_weight=self.cls_grad)
            sl = slice(2, LMAX_QLM + 1)
            np.testing.assert_allclose(N0[sl] * r_fid[sl], 1., rtol=1e-5)

    def test_cache_filenames(self):
        itb = ib.IterativeBiases(NLEV_T, NLEV_P, BEAM_FWHM, LMIN_IVF, LMAX_IVF, LMAX_QLM, self.cls_unl)
        fn = lambda version: itb._generate_cache_filename("p_p", 3, itb.cls_unl_fid, itb.cls_noise_fid, version)
        self.assertEqual(fn(""), "n0n1_ref_p_p_it3")  # unchanged, existing caches are still found
        self.assertEqual(fn("wN1"), "vwN1_n0n1_ref_p_p_it3")
        itb.use_grad_cls = True
        self.assertEqual(fn(""), "gradcls_n0n1_ref_p_p_it3")
        self.assertEqual(fn("wG"), "gradcls_vwG_n0n1_ref_p_p_it3")
        itb.use_grad_weights = True
        self.assertEqual(fn(""), "gradw_gradcls_n0n1_ref_p_p_it3")


@mock.patch.object(ib, "compute_n1", _zero_n1)
class LmaxDelens(unittest.TestCase):
    """lmax_qlm only sets the range of the outputs, lmax_delens that of the delensing."""

    @classmethod
    def setUpClass(cls):
        path = os.path.join(os.path.dirname(plancklens.__file__), "data", "cls",
                            "FFP10_wdipole_lenspotentialCls.dat")
        cls.cls_unl = pl_utils.camb_clfile(path)

    def _itb(self, lmax_qlm=LMAX_QLM, lmax_ivf=LMAX_IVF, **kwargs):
        return ib.IterativeBiases(NLEV_T, NLEV_P, BEAM_FWHM, LMIN_IVF, lmax_ivf, lmax_qlm, self.cls_unl, **kwargs)

    def test_lmax_qlm_is_output_only(self):
        lmax_low = LMAX_IVF // 2  # below lmax_ivf
        low, high = self._itb(lmax_low), self._itb(LMAX_QLM)
        for dels_low, dels_high in zip(low.get_delensed_cls("p_p", 2), high.get_delensed_cls("p_p", 2)):
            for cls_low, cls_high in zip(dels_low, dels_high):
                for k in cls_high:
                    np.testing.assert_array_equal(cls_low[k], cls_high[k], err_msg=k)
        res_low, res_high = low.get_n0_n1("p_p", 2), high.get_n0_n1("p_p", 2)
        self.assertEqual(res_low.shape, (4, lmax_low + 1))
        self.assertEqual(res_high.shape, (4, LMAX_QLM + 1))
        # plancklens' N0 and responses depend on their output lmax at the 5e-6 level at L = 2
        np.testing.assert_allclose(res_low[:, 2:], res_high[:, 2:lmax_low + 1], rtol=1e-5)

    def test_lmax_delens_cuts_delensing(self):
        clpp = self.cls_unl["pp"]
        lmax_cut = LMAX_IVF // 2
        bb = {}
        for lmax_delens, lmax_expected in [(None, LMAX_IVF), (lmax_cut, lmax_cut)]:
            res = self._itb(lmax_delens=lmax_delens).get_delensed_cls("p_p", 1)[1][1]
            bb[lmax_expected] = res["bb"][LMIN_IVF:LMAX_IVF + 1]
            self.assertTrue(np.all(res["pp"][2:lmax_expected + 1] < clpp[2:lmax_expected + 1] * (1 - 1e-6)))
            np.testing.assert_allclose(res["pp"][lmax_expected + 1:], clpp[lmax_expected + 1:], rtol=1e-12)
        self.assertTrue(np.all(bb[lmax_cut] > bb[LMAX_IVF]))  # fewer lenses removed, more residual B

    def test_default_is_largest_lmax_ivf(self):
        self.assertEqual(self._itb(lmax_ivf=(1000, 1500, 1200)).lmax_delens, 1500)

    def test_n1_box(self):
        """lmax_box only limits lmax_delens if N1 enters the iterations."""
        itb = self._itb(lmax_qlm=500, lmax_box=1000)
        itb.get_delensed_cls("p_p", 0)
        with self.assertRaises(AssertionError):
            itb.get_delensed_cls("p_p", 0, version="wN1")

    def test_cache_hash(self):
        """A cache directory is only reused with the same settings."""
        with tempfile.TemporaryDirectory() as lib_dir:
            self._itb(lib_dir=lib_dir)
            self._itb(lib_dir=lib_dir, lmax_delens=LMAX_IVF)  # same as the default
            for changed in [dict(lmax_delens=LMAX_QLM), dict(lmin_box=20), dict(lmax_box=4000),
                            dict(lmax_ivf=(LMAX_IVF - 500, LMAX_IVF, LMAX_IVF), lmax_delens=LMAX_IVF)]:
                with self.subTest(changed), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(AssertionError):
                        self._itb(lib_dir=lib_dir, **changed)


if __name__ == "__main__":
    unittest.main()
