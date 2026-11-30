"""
Libraries of the lensing estimates of a set of simulations, and of their power spectra.

Modelled on plancklens' qest.library and qecl.library, for the outputs of the MAP iterations
(delensalot.core.iterator.cs_iterator):

    plms = MapPlms(lambda idx: param.libdir_iterators('p_p', idx, version, qe_version, tol, eps),
                   param.lmax_qlm, param.mmax_qlm, lib_dir=opj(TEMP, 'map_plms'))
    inputs = InputPlms(param.sims.sims_cmb_len.get_sim_plm, param.lmax_qlm, param.mmax_qlm)

    cls_map = MapQcls(opj(TEMP, 'cls_map'), plms, plms, mc_sims_mf=np.arange(100, 200), fsky=fsky)
    cls_map.get_sim_qcl(idx, itr)                  # MAP spectrum of sim idx at iteration itr
    cls_map.get_sim_stats_qcl(itr, np.arange(100)).mean()

    cls_map_in = MapQcls(opj(TEMP, 'cls_map_in'), plms, inputs, mc_sims_mf=np.arange(100, 200), split_mf=False)
    cls_in = MapQcls(opj(TEMP, 'cls_in'), inputs, inputs)

A library of estimates is any object with get_sim_plm(idx, itr), get_sim_plm_mf(itr, mc_sims, exclude),
hashdict() and the attributes lmax_qlm, mmax_qlm: MapPlms (MAP iterations), InputPlms (input lensing
potential), QePlms (quadratic estimates of a plancklens qest library) and ShuffledPlms (remapped sim
indices). MapQcls takes any two of them.

The spectra are mean-field subtracted and divided by fsky, but not normalised: dividing by the
Wiener filter or response, and subtracting the biases, is left to the caller.
"""

import hashlib
import json
import os
from typing import Callable, Iterable, Optional

import numpy as np
from plancklens import utils as pl_utils

from delensalot.core import cachers
from delensalot.core import mpi
from delensalot.core.iterator import statics
from delensalot.utility.utils_hp import Alm, alm2cl, alm_copy


def _canonical(obj):
    """JSON-compatible version of a hashdict: arrays replaced by their SHA1, numpy scalars by Python ones."""
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return 'sha1:' + hashlib.sha1(np.ascontiguousarray(obj)).hexdigest()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    return str(obj)


def _check_hashdict(lib_dir: str, hashdict: dict) -> None:
    """Stores the settings in lib_dir on first use; on later uses, raises if they changed.

    This keeps a cache directory from silently returning results computed with other settings.
    """
    fn = os.path.join(lib_dir, 'hashdict.json')
    hashdict = _canonical(hashdict)
    if mpi.rank == 0:
        os.makedirs(lib_dir, exist_ok=True)
        if not os.path.exists(fn):
            with open(fn, 'w') as f:
                json.dump(hashdict, f, indent=1, sort_keys=True)
    mpi.barrier()
    with open(fn) as f:
        stored = json.load(f)
    if stored != hashdict:
        keys = sorted(k for k in set(stored) | set(hashdict) if stored.get(k) != hashdict.get(k))
        raise ValueError(f"{lib_dir} holds results computed with other settings (differing: {', '.join(keys)}; "
                         f"see {fn}). Use another lib_dir, or delete this one.")


def _zeros_alm(lmax: int, mmax: int) -> np.ndarray:
    return np.zeros(Alm.getsize(lmax, mmax), dtype=complex)


def _leave_out(mf: np.ndarray, mc_sims: np.ndarray, exclude: Iterable[int],
               get_plm: Callable[[int], np.ndarray]) -> np.ndarray:
    """Mean over mc_sims without the sims in exclude, from the mean mf over all of mc_sims."""
    excl = [i for i in np.unique(np.asarray(exclude, dtype=int)) if i in mc_sims]
    if not excl:
        return mf
    if len(excl) == len(mc_sims):
        return np.zeros_like(mf)
    return (len(mc_sims) * mf - sum(get_plm(i) for i in excl)) / (len(mc_sims) - len(excl))


class MapPlms:
    """MAP lensing estimates of a set of simulations, read from the iterator directories.

    The estimate of sim idx at iteration itr is the file phi_plm_itXXX.npy of its iterator directory
    if present. Otherwise it is rebuilt from the starting point phi_plm_it000.npy and the steps stored
    in hessian/, and written to phi_plm_itXXX.npy if cache_plms.

    Args:
        libdir_iterators: function returning the iterator directory of a simulation index, e.g.
            lambda idx: param.libdir_iterators('p_p', idx, version, qe_version, tol, eps)
        lmax_qlm: maximum multipole of the estimates (as in the iterators)
        mmax_qlm: maximum m of the estimates (default: lmax_qlm)
        lib_dir: directory caching the mean fields. None: kept in memory only
        cache_plms: write phi_plm_itXXX.npy in the iterator directories when rebuilding an estimate
    """

    def __init__(self, libdir_iterators: Callable[[int], str], lmax_qlm: int, mmax_qlm: Optional[int] = None,
                 lib_dir: Optional[str] = None, cache_plms: bool = True):
        self.libdir_iterators = libdir_iterators
        self.lmax_qlm = int(lmax_qlm)
        self.mmax_qlm = int(lmax_qlm if mmax_qlm is None else mmax_qlm)
        self.cache_plms = cache_plms
        if lib_dir is None:
            self._cacher = cachers.cacher_mem(safe=True)
        else:
            _check_hashdict(lib_dir, self.hashdict())
            self._cacher = cachers.cacher_npy(lib_dir)

    def hashdict(self) -> dict:
        """Settings identifying the estimates (the runs are identified by the directory of sim 0)."""
        return {'type': 'MapPlms', 'libdir_sim0': os.path.abspath(self.libdir_iterators(0)),
                'lmax_qlm': self.lmax_qlm, 'mmax_qlm': self.mmax_qlm}

    def _fn_plm(self, idx: int, itr: int) -> str:
        return os.path.join(self.libdir_iterators(int(idx)), f'phi_plm_it{int(itr):03d}.npy')

    def get_sim_plm(self, idx: int, itr: int) -> np.ndarray:
        """MAP estimate (alm array) of simulation idx at iteration itr (0: starting point of the iterations)."""
        fn = self._fn_plm(idx, itr)
        if os.path.exists(fn):
            plm = np.load(fn)
        else:
            libdir = self.libdir_iterators(int(idx))
            if not statics.rec.is_iter_done(libdir, itr):
                raise FileNotFoundError(f"iteration {itr} of sim {idx} not found in {libdir}")
            plms = statics.rec.load_plms(libdir, [itr])
            if not plms:  # a step below itr is missing, e.g. deleted by clear_hessian
                raise FileNotFoundError(f"cannot rebuild iteration {itr} of sim {idx}: steps missing in {libdir}/hessian")
            plm = plms[0]
            if self.cache_plms:
                np.save(fn, plm)
        assert plm.size == Alm.getsize(self.lmax_qlm, self.mmax_qlm), \
            f"sim {idx}: plm of size {plm.size}, which does not match lmax_qlm={self.lmax_qlm}, mmax_qlm={self.mmax_qlm}"
        return plm

    def get_sim_plm_mf(self, itr: int, mc_sims, exclude: Iterable[int] = ()) -> np.ndarray:
        """Mean field: mean of the estimates of the sims mc_sims at iteration itr, without the sims in exclude.

        The mean over all of mc_sims is cached; leaving sims out costs one estimate load per sim left out.
        """
        mcs = np.unique(np.asarray(mc_sims, dtype=int))
        if mcs.size == 0:
            return _zeros_alm(self.lmax_qlm, self.mmax_qlm)
        fn = f'plm_mf_it{int(itr):03d}_{pl_utils.mchash(mcs)}'
        if not self._cacher.is_cached(fn):
            mf = _zeros_alm(self.lmax_qlm, self.mmax_qlm)
            for idx in mcs:
                mf += self.get_sim_plm(idx, itr)
            self._cacher.cache(fn, mf / mcs.size)
        return _leave_out(self._cacher.load(fn), mcs, exclude, lambda i: self.get_sim_plm(i, itr))

    def is_iter_done(self, idx: int, itr: int) -> bool:
        """True if iteration itr of sim idx is available."""
        return statics.rec.is_iter_done(self.libdir_iterators(int(idx)), itr)

    def maxiterdone(self, idx: int) -> int:
        """Last iteration available for sim idx (-1 if none)."""
        return statics.rec.maxiterdone(self.libdir_iterators(int(idx)))

    def sims_done(self, itr: int, sims: Iterable[int]) -> np.ndarray:
        """The sims, among sims, for which iteration itr is available."""
        return np.array([idx for idx in sims if self.is_iter_done(idx, itr)], dtype=int)

    def clear_hessian(self, idx: int, itr: int) -> None:
        """Saves disk space: writes phi_plm_itXXX.npy for iteration itr, then deletes the steps stored in
        hessian/ before it.

        Use it with the last iteration: the iterations of this sim cannot be continued afterwards, and
        the estimates at other iterations can only be loaded if their phi_plm_itXXX.npy was written before.
        """
        fn = self._fn_plm(idx, itr)
        if not os.path.exists(fn):
            np.save(fn, self.get_sim_plm(idx, itr))
        hessian = os.path.join(self.libdir_iterators(int(idx)), 'hessian')
        for k in range(int(itr)):
            for name in (f'rlm_sn_{k}_p.npy', f'rlm_yn_{k}_p.npy'):
                if os.path.exists(os.path.join(hessian, name)):
                    os.remove(os.path.join(hessian, name))


class InputPlms:
    """Input lensing potentials of the simulations, as a library of estimates whose mean field is zero.

    Args:
        get_sim_plm: function returning the input lensing potential alm of a simulation index, at any
            lmax (e.g. param.sims.sims_cmb_len.get_sim_plm); it is cut to lmax_qlm, mmax_qlm
        lmax_qlm: maximum multipole of the output
        mmax_qlm: maximum m of the output (default: lmax_qlm)
        lib_dir: directory caching the cut alms. None: no caching
    """

    def __init__(self, get_sim_plm: Callable[[int], np.ndarray], lmax_qlm: int, mmax_qlm: Optional[int] = None,
                 lib_dir: Optional[str] = None):
        self._get_sim_plm = get_sim_plm
        self.lmax_qlm = int(lmax_qlm)
        self.mmax_qlm = int(lmax_qlm if mmax_qlm is None else mmax_qlm)
        self._hashdict = None
        self._cacher = None
        if lib_dir is not None:
            _check_hashdict(lib_dir, self.hashdict())
            self._cacher = cachers.cacher_npy(lib_dir)

    def hashdict(self) -> dict:
        """Settings identifying the inputs: the input of sim 0 (rounded to float16) and the alm layout."""
        if self._hashdict is None:
            plm0 = np.ascontiguousarray(self._get_cut(0))
            self._hashdict = {'type': 'InputPlms', 'lmax_qlm': self.lmax_qlm, 'mmax_qlm': self.mmax_qlm,
                              'plm0': hashlib.sha1(plm0.view(np.float64).astype(np.float16)).hexdigest()}
        return self._hashdict

    def _get_cut(self, idx: int) -> np.ndarray:
        return alm_copy(self._get_sim_plm(int(idx)), None, self.lmax_qlm, self.mmax_qlm)

    def get_sim_plm(self, idx: int, itr: Optional[int] = None) -> np.ndarray:
        """Input lensing potential alm of sim idx (itr is ignored)."""
        if self._cacher is None:
            return self._get_cut(idx)
        fn = f'plm_input_{int(idx):04d}'
        if not self._cacher.is_cached(fn):
            self._cacher.cache(fn, self._get_cut(idx))
        return self._cacher.load(fn)

    def get_sim_plm_mf(self, itr: int, mc_sims, exclude: Iterable[int] = ()) -> np.ndarray:
        """Zero: the input has no mean field."""
        return _zeros_alm(self.lmax_qlm, self.mmax_qlm)


class QePlms:
    """Quadratic estimates of a plancklens qest library, as a library of estimates (itr is ignored).

    Unlike with plancklens' qecl, the mean field can leave out the sim being analysed, so the
    mean-field sims can overlap the analysed ones.

    Args:
        qlms: plancklens qest library, e.g. param.qlms_dd
        k: estimator key, e.g. 'p_p'
        lmax_qlm: maximum multipole of the output (the quadratic estimates are cut to it)
        mmax_qlm: maximum m of the output (default: lmax_qlm)
    """

    def __init__(self, qlms, k: str, lmax_qlm: int, mmax_qlm: Optional[int] = None):
        self.qlms = qlms
        self.k = k
        self.lmax_qlm = int(lmax_qlm)
        self.mmax_qlm = int(lmax_qlm if mmax_qlm is None else mmax_qlm)

    def hashdict(self) -> dict:
        return {'type': 'QePlms', 'qlms': self.qlms.hashdict(), 'k': self.k,
                'lmax_qlm': self.lmax_qlm, 'mmax_qlm': self.mmax_qlm}

    def _cut(self, qlm: np.ndarray) -> np.ndarray:
        return alm_copy(qlm, None, self.lmax_qlm, self.mmax_qlm)

    def get_sim_plm(self, idx: int, itr: Optional[int] = None) -> np.ndarray:
        """Unnormalised quadratic estimate of sim idx (itr is ignored)."""
        return self._cut(self.qlms.get_sim_qlm(self.k, int(idx)))

    def get_sim_plm_mf(self, itr: int, mc_sims, exclude: Iterable[int] = ()) -> np.ndarray:
        """Mean of the quadratic estimates of the sims mc_sims, without the sims in exclude (itr is ignored)."""
        mcs = np.unique(np.asarray(mc_sims, dtype=int))
        if mcs.size == 0:
            return _zeros_alm(self.lmax_qlm, self.mmax_qlm)
        mf = self._cut(self.qlms.get_sim_qlm_mf(self.k, mcs))
        return _leave_out(mf, mcs, exclude, self.get_sim_plm)


class ShuffledPlms:
    """Another library of estimates with remapped sim indices: sim idx here is sim shuffle(idx) of plms.

    E.g. for the spectra of two MAP estimates sharing their lensing field but not their CMB.

    Args:
        plms: library of estimates
        shuffle: function mapping a sim index of this library to a sim index of plms
        nhash: the shuffle is identified in hashdict() by its values on range(nhash)
    """

    def __init__(self, plms, shuffle: Callable[[int], int], nhash: int = 100):
        self.plms = plms
        self.shuffle = shuffle
        self.nhash = nhash
        self.lmax_qlm = plms.lmax_qlm
        self.mmax_qlm = plms.mmax_qlm

    def hashdict(self) -> dict:
        return {'type': 'ShuffledPlms', 'plms': self.plms.hashdict(),
                'shuffle': [int(self.shuffle(i)) for i in range(self.nhash)]}

    def get_sim_plm(self, idx: int, itr: Optional[int] = None) -> np.ndarray:
        return self.plms.get_sim_plm(int(self.shuffle(int(idx))), itr)

    def get_sim_plm_mf(self, itr: int, mc_sims, exclude: Iterable[int] = ()) -> np.ndarray:
        remap = lambda sims: [int(self.shuffle(int(i))) for i in np.atleast_1d(sims)]
        return self.plms.get_sim_plm_mf(itr, remap(mc_sims), exclude=remap(exclude))


class MapQcls:
    """Cross-spectra, sim by sim, of the estimates of two libraries: like plancklens.qecl.library.

    The spectrum of sim idx at iteration itr is the cross-spectrum of (A - MF_A) and (B - MF_B), with A, B
    the estimates of sim idx and MF_A, MF_B the mean fields of each library. The mean fields leave out
    sim idx, so the mean-field sims can overlap the analysed ones.

    Args:
        lib_dir: directory caching the spectra. It stores the settings and refuses other ones.
        plmsA, plmsB: libraries of estimates with the same alm layout (MapPlms, InputPlms, QePlms,
            ShuffledPlms). They can be the same object.
        mc_sims_mf: sims used for the mean fields.
        split_mf: if True (as plancklens), leg A uses mc_sims_mf[0::2] and leg B mc_sims_mf[1::2], so that
            the noise of the mean-field estimates does not bias auto-spectra. If False, both legs use all of
            mc_sims_mf: the better choice for a cross with InputPlms, whose mean field is zero.
        fsky: the spectra are divided by it, e.g. the mask moment mean(w^4) for QE or MAP auto-spectra.
            It is applied when the spectra are returned, not cached, so it can be changed freely.
    """

    def __init__(self, lib_dir: str, plmsA, plmsB, mc_sims_mf=(), split_mf: bool = True, fsky: float = 1.):
        assert (plmsA.lmax_qlm, plmsA.mmax_qlm) == (plmsB.lmax_qlm, plmsB.mmax_qlm), \
            "the two libraries must have the same lmax_qlm and mmax_qlm"
        self.lib_dir = lib_dir
        self.plmsA = plmsA
        self.plmsB = plmsB
        self.lmax_qlm = plmsA.lmax_qlm
        self.mmax_qlm = plmsA.mmax_qlm
        mcs = np.asarray(mc_sims_mf, dtype=int)
        if split_mf:
            self.mc_sims_mfA, self.mc_sims_mfB = np.unique(mcs[0::2]), np.unique(mcs[1::2])
        else:
            self.mc_sims_mfA = self.mc_sims_mfB = np.unique(mcs)
        self.fsky = float(fsky)
        _check_hashdict(lib_dir, self.hashdict())

    def hashdict(self) -> dict:
        return {'type': 'MapQcls', 'plmsA': self.plmsA.hashdict(), 'plmsB': self.plmsB.hashdict(),
                'mc_sims_mfA': pl_utils.mchash(self.mc_sims_mfA), 'mc_sims_mfB': pl_utils.mchash(self.mc_sims_mfB)}

    def get_sim_qcl(self, idx: int, itr: int, lmax: Optional[int] = None, recache: bool = False) -> np.ndarray:
        """Mean-field subtracted cross-spectrum of sim idx at iteration itr, divided by fsky.

        itr is ignored by the InputPlms and QePlms legs; use e.g. itr=0 for QE spectra.
        """
        idx, itr = int(idx), int(itr)
        fn = os.path.join(self.lib_dir, f'qcl_it{itr:03d}_sim{idx:04d}.npy')
        if recache or not os.path.exists(fn):
            plmA = self.plmsA.get_sim_plm(idx, itr) - self.plmsA.get_sim_plm_mf(itr, self.mc_sims_mfA, exclude=[idx])
            plmB = self.plmsB.get_sim_plm(idx, itr) - self.plmsB.get_sim_plm_mf(itr, self.mc_sims_mfB, exclude=[idx])
            np.save(fn, alm2cl(plmA, plmB, self.lmax_qlm, self.mmax_qlm, None))
        qcl = np.load(fn)
        return (qcl if lmax is None else qcl[:lmax + 1]) / self.fsky

    def get_sim_stats_qcl(self, itr: int, mc_sims, lmax: Optional[int] = None, docov: bool = False):
        """plancklens.utils.stats (mean, sigmas, ...) of the spectra of the sims mc_sims at iteration itr.

        Spectra not cached yet are computed here by every MPI rank: compute them beforehand, split over
        ranks (e.g. get_sim_qcl for the sims mc_sims[mpi.rank::mpi.size]), when running with MPI.
        """
        lmax = self.lmax_qlm if lmax is None else min(lmax, self.lmax_qlm)
        stats = pl_utils.stats(lmax + 1, docov=docov)
        for idx in mc_sims:
            stats.add(self.get_sim_qcl(idx, itr, lmax=lmax))
        return stats
