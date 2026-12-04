"""
Realisation-dependent N0 (RDN0) biases of simulations, as computed by delensalot.biases.rdn0_cs.

    MapRdn0: RDN0 of the MAP estimates, read from the files rdn0_cs.export_dsss writes
    QeRdn0: RDN0, MC-N0 and MC-N1 of the quadratic estimator, computed by rdn0_cs from a parameter file
    effective_response: effective normalisation from the mean RDN0 of simulations

The biases are returned unnormalised and for the lensing potential: divide them by the square of the
response (or of the Wiener filter) to normalise them.
"""

import os

import numpy as np
from scipy.interpolate import UnivariateSpline
from plancklens import nhl
from plancklens import utils as pl_utils

from delensalot.biases import rdn0_cs


def _from_file_units(cl: np.ndarray) -> np.ndarray:
    """rdn0_cs stores the spectra divided by 1e7 L^2 (L + 1)^2 / 4: undoes it."""
    ls = np.arange(len(cl), dtype=float)
    return cl * 0.25 * ls ** 2 * (ls + 1) ** 2 * 1e7


class MapRdn0:
    """RDN0 of the MAP estimates of simulations, from the files written by rdn0_cs.export_dsss.

    For sim idx at iteration itr, RDN0 = 4 ds - 2 ss: ds is the mean spectrum of estimates with one leg on
    the data (sim idx) and the other on simulations, ss that of estimates with both legs on simulations.
    Returned unnormalised, and not divided by fsky.

    Args:
        qe_key, suffix, version: identify the outputs of rdn0_cs (see rdn0_cs.output_sim)
        mcs: simulations used for the RDN0
        Nroll: how they are paired (see rdn0_cs._ss_dict)
        rdn0tol: CG tolerance of the RDN0 run (part of the file names unless 5)
        libdir_iterators: function returning the iterator directory of a sim index. Only needed to write
            the missing files, from the ds and ss spectra that rdn0_cs cached in the iterator directories.
    """

    def __init__(self, qe_key: str, suffix: str, version: str = '', mcs=np.arange(0, 96), Nroll: int = 8,
                 rdn0tol: float = 5., libdir_iterators=None):
        self.qe_key = qe_key
        self.suffix = suffix
        self.version = version
        self.mcs = np.asarray(mcs, dtype=int)
        self.Nroll = Nroll
        self.rdn0tol = rdn0tol
        self.libdir_iterators = libdir_iterators

    def fn(self, idx: int, itr: int) -> str:
        """File holding the RDN0 terms of sim idx at iteration itr."""
        return os.path.join(rdn0_cs.output_sim(self.qe_key, self.suffix, self.version, int(idx)),
                            rdn0_cs.fn_cls_dsss(itr, self.mcs, self.Nroll, self.rdn0tol))

    def get_sim_rdn0(self, idx: int, itr: int, recache: bool = False):
        """Returns rdn0, ds, ss of sim idx at iteration itr. Writes the file first if missing, or if recache."""
        fn = self.fn(idx, itr)
        if recache or not os.path.exists(fn):
            if self.libdir_iterators is None:
                raise FileNotFoundError(f"{fn} not found. Give libdir_iterators to write it from the ds and ss "
                                        "spectra computed by rdn0_cs.")
            rdn0_cs.export_dsss(itr, self.qe_key, self.libdir_iterators(int(idx)), self.suffix, int(idx), self.version,
                                rdn0_cs._ss_dict(self.mcs, self.Nroll), self.mcs, self.Nroll, self.rdn0tol)
        ds, ss = np.loadtxt(fn)[:, :2].T
        ds, ss = _from_file_units(ds), _from_file_units(ss)
        return 4 * ds - 2 * ss, ds, ss

    def sims_done(self, itr: int, sims) -> np.ndarray:
        """The sims, among sims, whose RDN0 file at iteration itr exists."""
        return np.array([idx for idx in sims if os.path.exists(self.fn(idx, itr))], dtype=int)

    def get_mean_rdn0(self, itr: int, sims) -> np.ndarray:
        """Mean RDN0 of the sims sims at iteration itr."""
        return np.mean([self.get_sim_rdn0(idx, itr)[0] for idx in sims], axis=0)


class QeRdn0:
    """RDN0, MC-N0 and MC-N1 of the quadratic estimator, computed by rdn0_cs from a parameter file.

    The sims 0 to Ndatasims - 1 serve as data, the sims Ndatasims to Ndatasims + Nmcsims - 1 for the
    Monte-Carlo terms. Returned unnormalised. rdn0_cs computes them with plancklens qecl libraries, so they
    are already divided by the fsky of these libraries.

    Args:
        param: parameter file module, as used by rdn0_cs
        qe_key: estimator key, e.g. 'p_p'
        Ndatasims, Nmcsims: numbers of data and Monte-Carlo sims, as above
        Nroll: how the Monte-Carlo sims are paired (see rdn0_cs._ss_dict)
        version: version of the rdn0_cs outputs
        ivfs: filtering for the semi-analytical RDN0 (default: param.ivfs). The other biases use param.ivfs.
        nhl_lib_dir: cache directory of the semi-analytical RDN0 (default: param.TEMP/nhllib)
    """

    def __init__(self, param, qe_key: str, Ndatasims: int = 40, Nmcsims: int = 100, Nroll: int = 10,
                 version: str = '', ivfs=None, nhl_lib_dir=None):
        self.param = param
        self.qe_key = qe_key
        self.Ndatasims = Ndatasims
        self.Nmcsims = Nmcsims
        self.Nroll = Nroll
        self.version = version
        self.ivfs = ivfs
        self.nhl_lib_dir = nhl_lib_dir
        self._nhllib = None

    def get_sim_rdn0(self, idx: int):
        """Returns rdn0, ds, ss of sim idx (rdn0 = 4 ds - 2 ss)."""
        rdn0, ds, ss = rdn0_cs.get_rdn0_qe(self.param, int(idx), self.qe_key, self.Ndatasims, self.Nmcsims, self.Nroll,
                                           version=self.version)
        return _from_file_units(rdn0), _from_file_units(ds), _from_file_units(ss)

    def get_mean_rdn0(self, sims) -> np.ndarray:
        """Mean RDN0 of the sims sims."""
        return np.mean([self.get_sim_rdn0(idx)[0] for idx in sims], axis=0)

    def get_mcn0(self, use_parfile: bool = False) -> np.ndarray:
        """MC-N0 = 2 ss, from the Monte-Carlo sims, or from the qcls_ss library of the parameter file if use_parfile."""
        return _from_file_units(rdn0_cs.get_mcn0_qe(self.param, self.qe_key, self.Ndatasims, self.Nmcsims, self.Nroll,
                                                    version=self.version, use_parfile=use_parfile))

    def get_mcn1(self) -> np.ndarray:
        """MC-N1 = 2 C_L(i, i') - 2 C_L(i, j), with i, i' two sims sharing their lensing field but not their CMB."""
        ss_n1 = _from_file_units(rdn0_cs.get_mcn1_qe(self.param, self.qe_key, self.Ndatasims, self.Nmcsims, self.Nroll,
                                                     self.version))
        return 2 * ss_n1 - 2 * self.get_sim_rdn0(0)[2]

    def get_sim_semi_rdn0(self, idx: int) -> np.ndarray:
        """Semi-analytical RDN0 of sim idx, from the spectra of its filtered maps (plancklens nhl_lib_simple)."""
        if self._nhllib is None:
            ivfs = self.param.ivfs if self.ivfs is None else self.ivfs
            cls_weight = ivfs.ivfs.cl if hasattr(ivfs, 'ivfs') else ivfs.cl
            lib_dir = self.nhl_lib_dir or os.path.join(self.param.TEMP, 'nhllib')
            self._nhllib = nhl.nhl_lib_simple(lib_dir, ivfs, cls_weight, self.param.lmax_qlm)
        return self._nhllib.get_sim_nhl(int(idx), self.qe_key, self.qe_key)


def effective_response(rdn0_mean: np.ndarray, r_fid: np.ndarray, fsky: float = 1., lmin: int = 0, lmax=None,
                       k: int = 3, s=None, spline: bool = True) -> np.ndarray:
    """Effective response from the mean unnormalised RDN0 of simulations, which divided by fsky is close to
    the response.

    With spline, the ratio of rdn0_mean / fsky to the fiducial response r_fid is fitted by a spline of degree
    k and smoothing s between lmin and lmax (default: len(r_fid) - 1), and r_fid is kept outside. Without,
    returns rdn0_mean / fsky.
    """
    if not spline:
        return rdn0_mean / fsky
    r_eff = np.array(r_fid, dtype=float)
    lmax = len(r_eff) - 1 if lmax is None else lmax
    ells = np.arange(lmin, lmax + 1)
    ratio = rdn0_mean[ells] / fsky * pl_utils.cli(r_eff[ells])
    r_eff[ells] = r_eff[ells] * UnivariateSpline(ells, ratio, k=k, s=s)(ells)
    return r_eff
