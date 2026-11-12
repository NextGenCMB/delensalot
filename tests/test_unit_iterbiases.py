"""unit test: iterative biases (delensalot.biases.iterbiases_clean) against plancklens.

iterbiases_clean extends plancklens.n0s.get_N0_iter with N1 inside the iterations. With N1
switched off, the delensed spectra and N0s at every iteration must match plancklens to
numerical precision, with and without imperfect E-mode knowledge in the delensing template.

E.g.,
    python3 -m unittest test_unit_iterbiases
"""
import os
import unittest
from unittest import mock

import numpy as np

import plancklens
from plancklens import n0s, utils as pl_utils

from delensalot.biases import iterbiases_clean as ib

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
        # rescaled in place), whereas iterbiases_clean returns the residual (1 - rho^2) Cpp, as without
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


if __name__ == "__main__":
    unittest.main()
