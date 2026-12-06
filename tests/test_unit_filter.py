"""
Unit tests: the MAP Wiener filter (delensalot.core.MAP.filter.Filter_3d).

The filter solves  A x = b  with
    A = D† B N⁻¹ B D + C⁻¹          (fwd_op, on the unlensed band)
    b = D† B N⁻¹ d                  (calc_prep, data band in, unlensed band out)
where D is the chain of secondaries (lensing, birefringence), B the beam, N⁻¹ the inverse noise and C the unlensed
CMB prior (E; B pinned to zero with a 1e20 inverse prior). Conjugate gradient needs A symmetric, and b has to be
built with the same forward model as A.

Tests (full sky, isotropic noise, polarization 'p'):
    1. fwd_op symmetric: <y, A x> = <A y, x>
         zero fields; lensing; rotation then lensing; lensing then rotation; each with one band and with two bands
    2. calc_prep is the adjoint of the forward model: <calc_prep(d), x> = <d, N⁻¹ B D x>
    3. preconditioner exact at zero fields: P A x = x for E and B
    4. CG solution at zero fields equals the analytic Wiener filter, per multipole

x and y carry E only in the symmetry tests: T is not used for 'p', and the 1e20 B prior would swamp the comparison
(B is covered by test 3).

Run with:
    python -m unittest tests/test_unit_filter.py -v
"""

import unittest
import tempfile
import numpy as np

from lenspyx.utils_hp import synalm

from delensalot.config import config_manager
from delensalot.core.MAP import operator
from delensalot.core.MAP.filter import Filter_3d
from delensalot.core.noise_model import NoiseModel
from delensalot.utility import fiducial_spectra
from delensalot.utility.utils_hp import Alm, almxfl, gauss_beam


# ── settings and helpers ─────────────────────────────────────────────────────

LMAX = 600                  # one band: data band = unlensed band = lensing band
LSKY, LPRI = 400, 600       # two bands: data band < unlensed band
NLEV_P, BEAM = 1.0, 3.0     # muK-arcmin, arcmin
NSIDE = 512                 # only for the noise model's pixel area (isotropic filtering works in alm space)
SHT_TR = 4
RNG = np.random.default_rng(7)

CLS_UNL = fiducial_spectra.load_spectra({'camb': 'FFP10_wdipole'})['unl']

_results = []

def record(name, err, tol):
    _results.append((name, err, tol, err < tol))


def set_bands(lm_max_sky, lm_max_pri, LM_max):
    """operators and the filter read their bands from the config singleton"""
    config_manager._global_config = config_manager.Bands(
        lm_max_sky=tuple(lm_max_sky), lm_max_pri=tuple(lm_max_pri), LM_max=tuple(LM_max),
        noisemodel_geominfo=('healpix', {'nside': NSIDE}))


def rand_alms(lmax, n=3, lmin=2):
    """random alms with real m = 0 and zero below lmin"""
    size = Alm.getsize(lmax, lmax)
    a = np.array([RNG.standard_normal(size) + 1j * RNG.standard_normal(size) for _ in range(n)])
    a[:, :lmax + 1] = a[:, :lmax + 1].real
    keep = (np.arange(lmax + 1) >= lmin).astype(float)
    return np.array([almxfl(ai, keep, lmax, False) for ai in a])


def e_only(a):
    a = a.copy(); a[0] = 0.; a[2] = 0.
    return a


def inner(x, y):
    """<x, y> over T, E, B alms, m > 0 counted twice"""
    tot = 0.
    for xi, yi in zip(x, y):
        l = Alm.getlmax(len(xi), None)
        tot += (np.dot(xi.conj(), yi) + np.dot(xi[l + 1:].conj(), yi[l + 1:])).real
    return tot


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def field_alms(cl_fn, lmax):
    ell = np.arange(lmax + 1, dtype=float)
    cl = np.zeros(lmax + 1); cl[1:] = cl_fn(ell[1:])
    return synalm(cl, lmax, lmax)


def make_filter(tmpdir, lsky, lpri, order=('lensing',), fields=True, cg_tol=1e-10):
    """Filter_3d built the way the transformer builds it, with lensing band = data band.
    order: secondaries in data-model order, e.g. ('birefringence', 'lensing') = rotate, then lens."""
    llens = lsky
    set_bands((lsky, lsky), (lpri, lpri), (llens, llens))
    bl = gauss_beam(BEAM / 180 / 60 * np.pi, lmax=lsky)
    tf = [bl, bl, bl]
    nm = NoiseModel(('healpix', {'nside': NSIDE}), {'T': NLEV_P / np.sqrt(2), 'P': NLEV_P})
    niv = operator.InverseNoiseVariance(nlev={'T': NLEV_P / np.sqrt(2), 'P': NLEV_P}, lm_max=(lsky, lsky), niv_desc=None,
                                        geom_lib=None, geominfo=('healpix', {'nside': NSIDE}), transferfunction=tf,
                                        libdir=tmpdir, sht_tr=SHT_TR, filtering_type='isotropic', data_key='p', noise_model=nm)
    beam = operator.Beam({'transferfunction': {'t': bl, 'e': bl, 'b': bl}, 'lm_max': (lsky, lsky), 'data_key': 'p'})
    ops = []
    for i, sec in enumerate(order):
        if sec == 'lensing':
            op = operator.Lensing({'libdir': tmpdir, 'data_key': 'p', 'LM_max': (llens, llens), 'lm_max_in': (lpri, lpri),
                                   'lm_max_out': (lsky, lsky), 'perturbative': False, 'component': ['p'], 'sht_tr': SHT_TR})
            if fields:   # deflection, C_L^dd = 1e-7 / (L(L+1)): rms ~1 arcmin
                op.set_field([field_alms(lambda L: 1e-7 / (L * (L + 1)), llens)])
            else:
                op.set_field([np.zeros(Alm.getsize(llens, llens), dtype=complex)])
        else:
            before_lensing = 'lensing' in order and i < list(order).index('lensing')
            lm = (lpri, lpri) if before_lensing else (lsky, lsky)
            op = operator.Birefringence({'libdir': tmpdir, 'LM_max': (llens, llens), 'lm_max': lm, 'component': ['f'],
                                         'perturbative': False, 'sht_tr': SHT_TR})
            # scale-invariant, A_CB = 1e-7 (zero field if fields=False)
            op.set_field(field_alms(lambda L: 2 * np.pi * 1e-7 / (L * (L + 1)), llens) if fields
                         else np.zeros(Alm.getsize(llens, llens), dtype=complex))
        ops.append(op)
    desc = {
        'libdir': tmpdir,
        'sec_operator': operator.Secondary(ops),
        'beam_operator': beam,
        'inv_operator': niv,
        'add_operator': operator.Add({}),
        'filtering_type': 'anisotropic',
        'sky_coverage': 'full',
        'chain_descr': [[0, ['diag_cl'], lpri, NSIDE, np.inf, cg_tol, (lambda i: i - 1)]],
        'cls_filt': {'ee': CLS_UNL['ee'][:lpri + 1]},
        'sht_tr': SHT_TR,
    }
    return Filter_3d(desc), bl


# ── tests ────────────────────────────────────────────────────────────────────

class TestFwdOpSymmetry(unittest.TestCase):
    """<y, A x> = <A y, x> for E-only x, y in the unlensed band"""

    def _check(self, name, lsky, lpri, order, fields=True, ntests=3, tol=1e-8):
        with tempfile.TemporaryDirectory() as d:
            filt, _ = make_filter(d, lsky, lpri, order=order, fields=fields)
            errs = []
            for _ in range(ntests):
                x, y = e_only(rand_alms(lpri)), e_only(rand_alms(lpri))
                Ax, Ay = filt.fwd_op(x.copy()), filt.fwd_op(y.copy())
                self.assertEqual(np.shape(Ax), (3, Alm.getsize(lpri, lpri)), f'{name}: fwd_op output shape')
                errs.append(rel(inner(y, Ax), inner(Ay, x)))
            record(f'fwd_op symmetry: {name}', max(errs), tol)
            self.assertLess(max(errs), tol, f'{name}: rel_error={max(errs):.2e}')

    def test_zero_fields(self):
        self._check('zero fields, one band', LMAX, LMAX, ('lensing',), fields=False)

    def test_lensing(self):
        self._check('lensing, one band', LMAX, LMAX, ('lensing',))

    def test_lensing_two_bands(self):
        self._check(f'lensing, two bands ({LPRI} -> {LSKY})', LSKY, LPRI, ('lensing',))

    def test_rotate_then_lens(self):
        self._check('rotate, then lens, one band', LMAX, LMAX, ('birefringence', 'lensing'))

    def test_rotate_then_lens_two_bands(self):
        self._check(f'rotate, then lens, two bands ({LPRI} -> {LSKY})', LSKY, LPRI, ('birefringence', 'lensing'))

    def test_lens_then_rotate(self):
        self._check('lens, then rotate, one band', LMAX, LMAX, ('lensing', 'birefringence'))

    def test_lens_then_rotate_two_bands(self):
        self._check(f'lens, then rotate, two bands ({LPRI} -> {LSKY})', LSKY, LPRI, ('lensing', 'birefringence'))


class TestCalcPrepAdjoint(unittest.TestCase):
    """calc_prep(d) = D† B N⁻¹ d has to be the adjoint of the forward model used in fwd_op:
    <calc_prep(d), x> = <d, N⁻¹ B D x>, d in the data band, x (E only) in the unlensed band"""

    def _check(self, name, lsky, lpri, order, ntests=3, tol=1e-8):
        with tempfile.TemporaryDirectory() as d:
            filt, _ = make_filter(d, lsky, lpri, order=order)
            errs = []
            for _ in range(ntests):
                dat, x = rand_alms(lsky), e_only(rand_alms(lpri))
                prep = filt.calc_prep(dat.copy())
                self.assertEqual(np.shape(prep), (3, Alm.getsize(lpri, lpri)), f'{name}: calc_prep output shape')
                Dx = filt.sec_operator.act(x.copy(), adjoint=False, backwards=False, out_sht_mode='STANDARD')
                NBDx = filt.inv_operator.act(filt.beam_operator.act(np.asarray(Dx), adjoint=False), adjoint=False)
                errs.append(rel(inner(prep, x), inner(dat, NBDx)))
            record(f'calc_prep adjoint: {name}', max(errs), tol)
            self.assertLess(max(errs), tol, f'{name}: rel_error={max(errs):.2e}')

    def test_lensing_two_bands(self):
        self._check(f'lensing, two bands ({LPRI} -> {LSKY})', LSKY, LPRI, ('lensing',))

    def test_rotate_then_lens_two_bands(self):
        self._check(f'rotate, then lens, two bands ({LPRI} -> {LSKY})', LSKY, LPRI, ('birefringence', 'lensing'))


class TestPreconditioner(unittest.TestCase):
    """At zero fields, full sky and isotropic noise the diagonal preconditioner is the exact inverse of fwd_op:
    P A x = x, separately for E and for B"""

    def test_exact_at_zero_fields(self, tol=1e-6):
        with tempfile.TemporaryDirectory() as d:
            filt, _ = make_filter(d, LMAX, LMAX, fields=False)
            x = rand_alms(LMAX); x[0] = 0.
            PAx = np.asarray(filt.preconditioner_op(filt.fwd_op(x.copy())))
            for k, lab in ((1, 'E'), (2, 'B')):
                err = np.sqrt(inner([PAx[k] - x[k]], [PAx[k] - x[k]]) / inner([x[k]], [x[k]]))
                record(f'preconditioner P A x = x, zero fields ({lab})', err, tol)
                self.assertLess(err, tol, f'{lab}: |PAx - x| / |x| = {err:.2e}')


class TestWienerFilterSolve(unittest.TestCase):
    """CG solution at zero fields = analytic Wiener filter per multipole:
    x_E = C b N⁻¹ d_E / (1 + C b² N⁻¹)"""

    def test_cg_vs_analytic(self, tol=1e-6):
        with tempfile.TemporaryDirectory() as d:
            filt, bl = make_filter(d, LMAX, LMAX, fields=False, cg_tol=1e-12)
            dat = rand_alms(LMAX)
            prep = filt.calc_prep(dat.copy())
            sol = np.zeros((3, Alm.getsize(LMAX, LMAX)), dtype=complex)
            filt.mchain.solve(sol, prep, filt.fwd_op, maxiter=200)

            ninv = (180 * 60 / np.pi / NLEV_P) ** 2 * np.ones(LMAX + 1)
            cee = CLS_UNL['ee'][:LMAX + 1]
            wf = np.where(cee > 0, cee * bl * ninv / (1. + cee * bl ** 2 * ninv), 0.)
            expect = almxfl(dat[1], wf, LMAX, False)
            err = np.sqrt(inner([sol[1] - expect], [sol[1] - expect]) / inner([expect], [expect]))
            record('CG Wiener filter vs analytic, zero fields (E)', err, tol)
            self.assertLess(err, tol, f'|x_CG - x_WF| / |x_WF| = {err:.2e}')


class TestZZZSummary(unittest.TestCase):   # ZZZ: runs last (unittest sorts classes alphabetically)
    def test_zzz_summary(self):
        GREEN, RED, RESET, BOLD = "\033[32m", "\033[31m", "\033[0m", "\033[1m"
        print(f"\n{BOLD}{'='*84}\n  MAP filter test summary  (one band {LMAX}, two bands {LPRI} -> {LSKY})\n{'='*84}{RESET}")
        print(f"  {'test':<62} {'error':>10}  {'tol':>8}  status")
        print(f"  {'-'*82}")
        for name, err, tol, ok in _results:
            print(f"  {name:<62} {err:>10.2e}  {tol:>8.0e}  {GREEN + 'PASS' + RESET if ok else RED + 'FAIL' + RESET}")
        print(f"  {'-'*82}\n  Overall: {GREEN + 'All passed' + RESET if all(r[3] for r in _results) else RED + 'Some FAILED' + RESET}\n{BOLD}{'='*84}{RESET}")


if __name__ == '__main__':
    unittest.main()
