"""
Unit tests: adjointness of MAP operators.

For each operator B we verify the dot-product identity
    <Bx, y> = <x, B†y>
using random Gaussian TEB alm vectors.

Tested operators (all in delensalot.core.MAP.operator):
    - Multiply              — scalar/complex multiplication
    - Beam                  — harmonic transfer function (diagonal, self-adjoint)
    - InverseNoiseVariance  — isotropic harmonic weighting (self-adjoint), and the map path
    - Birefringence         — pixel-space polarization rotation
    - Lensing               — curved-sky remapping, one band and two bands (unlensed band > data band)
    - Secondary             — chains of Birefringence and Lensing, both orders, one band and two bands

Expected relative errors:
    - Algebraic ops (Multiply, Beam, InverseNoiseVariance): ~ machine precision (< 1e-12)
    - Birefringence, Lensing, Secondary:                   < 1e-8 (seen: 1e-13 or better)

The operators take their geometry band from the config singleton, so the bands are set here
directly (no full configuration needed).

Run with:
    python -m unittest tests/test_unit_operators.py -v
"""

import unittest
import tempfile
import os
import numpy as np

from lenspyx.lensing import get_geom
from lenspyx.utils_hp import synalm

from delensalot.config import config_manager
from delensalot.core.MAP import operator
from delensalot.core.noise_model import NoiseModel
from delensalot.utility.utils_hp import Alm, gauss_beam


# ── helpers ──────────────────────────────────────────────────────────────────

LMAX    = 1000   # large enough for SHT accuracy, small enough for speed
MMAX    = LMAX
LM_MAX  = (LMAX, MMAX)
LSKY, LPRI = 600, 1000   # two bands: data band, unlensed band
SHT_TR  = 4      # number of SHT threads
RNG     = np.random.default_rng(42)


def set_bands(lm_max_sky=LM_MAX, lm_max_pri=LM_MAX, LM_max=LM_MAX):
    """operators read their geometry band from the config singleton"""
    config_manager._global_config = config_manager.Bands(
        lm_max_sky=tuple(lm_max_sky), lm_max_pri=tuple(lm_max_pri), LM_max=tuple(LM_max),
        noisemodel_geominfo=('healpix', {'nside': 512}))

set_bands()   # one band for everything unless a test sets two


def rand_alms(lmax=LMAX, mmax=MMAX, n=3):
    """Return n random complex alm arrays of size Alm.getsize(lmax, mmax)."""
    size = Alm.getsize(lmax, mmax)
    alms = np.array([
        RNG.standard_normal(size) + 1j * RNG.standard_normal(size)
        for _ in range(n)
    ], dtype=complex)
    alms[:, :lmax + 1] = alms[:, :lmax + 1].real   # m = 0 is real for real fields; operators through real maps drop Im(m = 0)
    return alms


def inner(x, y):
    """Hermitian inner product <x, y> = Re sum_{i,lm} x_i^{lm*} y_i^{lm}

    where m>0 modes are counted twice (standard alm convention).
    This is correct for testing <Bx, y> = <x, B†y> with complex operators.

    Note: hp.alm2cl(x,y) gives the real part of the *power spectrum* which
    includes a 1/(2l+1) normalisation — do NOT use it here.
    """
    result = 0.0
    for xi, yi in zip(x, y):
        # all m counted once
        dot = np.dot(xi.conj(), yi)
        # m>0 modes: add again (healpy ordering: m=0 block is first lmax+1 entries)
        lmax = Alm.getlmax(len(xi), None)
        dot += np.dot(xi[lmax + 1:].conj(), yi[lmax + 1:])
        result += dot.real
    return result


def rel_error(lhs, rhs):
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)


# Global results collector for the summary
_results = []

def record(name, err, tol, passed):
    _results.append((name, err, tol, passed))


def make_geomlib(lmax=LMAX):
    return get_geom(('thingauss', {'lmax': lmax + 300, 'smax': 3}))


def make_beam_desc(lmax=LMAX, beam_fwhm_amin=1.0):
    bl = gauss_beam(beam_fwhm_amin / 180 / 60 * np.pi, lmax=lmax)
    return {
        'data_key': 'p',
        'lm_max': (lmax, lmax),
        'transferfunction': {'t': bl, 'e': bl, 'b': bl},
    }


def make_lensing_op(tmpdir, lm_max_in=LM_MAX, lm_max_out=LM_MAX, LM_max=LM_MAX):
    """lm_max_in: unlensed band, lm_max_out: data band (forward lenses in -> out)"""
    desc = {
        'libdir':      tmpdir,
        'data_key':    'p',
        'LM_max':      LM_max,
        'lm_max_in':   lm_max_in,
        'lm_max_out':  lm_max_out,
        'perturbative': False,
        'component':   ['p'],
        'sht_tr':      SHT_TR,
    }
    op = operator.Lensing(desc)
    # set_field takes the deflection: C_L^dd = 1e-7 / (L(L+1)), rms deflection ~1 arcmin
    lmax = LM_max[0]
    ell = np.arange(lmax + 1, dtype=float)
    cl_d = np.zeros(lmax + 1); cl_d[1:] = 1e-7 / (ell[1:] * (ell[1:] + 1))
    op.set_field([synalm(cl_d, lmax, lmax)])
    return op


def make_birefringence_op(tmpdir, lm_max=LM_MAX, LM_max=LM_MAX):
    """lm_max: band of the alms it acts on (unlensed band if before lensing, data band if after)"""
    desc = {
        'libdir':      tmpdir,
        'LM_max':      LM_max,
        'lm_max':      lm_max,
        'component':   ['f'],
        'perturbative': False,
        'sht_tr':      SHT_TR,
    }
    op = operator.Birefringence(desc)
    # scale-invariant birefringence, A_CB = 1e-7: rms angle ~1e-3 rad
    lmax = LM_max[0]
    ell = np.arange(lmax + 1, dtype=float)
    cl_b = np.zeros(lmax + 1); cl_b[1:] = 2 * np.pi * 1e-7 / (ell[1:] * (ell[1:] + 1))
    op.set_field(synalm(cl_b, lmax, lmax))
    return op


def check_adjoint(testcase, fwd, adj, lin, lout, name, ntests=3, tol=1e-8):
    """<fwd x, y> = <x, adj y> with x in band lin and y in band lout; also checks the output bands"""
    errs = []
    for t in range(ntests):
        x, y = rand_alms(lin, lin), rand_alms(lout, lout)
        Bx, BTy = np.asarray(fwd(x.copy())), np.asarray(adj(y.copy()))
        testcase.assertEqual(Bx.shape, (3, Alm.getsize(lout, lout)), f'{name}: forward output shape')
        testcase.assertEqual(BTy.shape, (3, Alm.getsize(lin, lin)), f'{name}: adjoint output shape')
        errs.append(rel_error(inner(Bx, y), inner(x, BTy)))
    record(name, max(errs), tol, max(errs) < tol)
    testcase.assertLess(max(errs), tol, f'{name}: rel_error={max(errs):.2e}')


# ── test cases ────────────────────────────────────────────────────────────────

class TestMultiplyAdjoint(unittest.TestCase):
    """Multiply: B†=B* (complex conjugate of scalar factor)."""

    def _check(self, factor, tol=1e-12):   # the inner products of random vectors partly cancel: ~1e-13 seen
        op = operator.Multiply({'factor': factor})
        x, y = rand_alms(), rand_alms()
        Bx  = op.act(x.copy())
        BTy = op.adjoint(y.copy())
        err = rel_error(inner(Bx, y), inner(x, BTy))
        record(f'Multiply adjoint (factor={factor})', err, tol, err < tol)
        self.assertLess(err, tol, f"factor={factor}: rel_error={err:.2e}")

    def test_real_factor(self):
        self._check(3.7)

    def test_complex_factor(self):
        self._check(2.0 + 1.5j)

    def test_unit_factor(self):
        self._check(1.0)


class TestBeamAdjoint(unittest.TestCase):
    """Beam: diagonal in harmonic space, self-adjoint for real transfer functions."""

    def test_adjoint(self):
        op = operator.Beam(make_beam_desc())
        errs = []
        for _ in range(3):
            x, y = rand_alms(), rand_alms()
            Bx  = op.act(x.copy(), adjoint=False)
            BTy = op.act(y.copy(), adjoint=True)
            err = rel_error(inner(Bx, y), inner(x, BTy))
            errs.append(err)
            self.assertLess(err, 1e-12, f"rel_error={err:.2e}")
        record('Beam adjoint', max(errs), 1e-12, max(errs) < 1e-12)

    def test_self_adjoint(self):
        """For real transfer function: Bx == B†x."""
        op = operator.Beam(make_beam_desc())
        x = rand_alms()
        Bx  = op.act(x.copy(), adjoint=False)
        BTx = op.act(x.copy(), adjoint=True)
        diff = np.max(np.abs(Bx - BTx))
        self.assertLess(diff, 1e-14, f"max|Bx - B†x|={diff:.2e}")


class TestInverseNoiseVarianceAdjoint(unittest.TestCase):
    """InverseNoiseVariance has two distinct code paths:

    ALM path (full sky, isotropic):
        input dtype complex → diagonal harmonic filter → output alm
        operator is square and self-adjoint: <N⁻¹x, y>_alm = <x, N⁻¹y>_alm

    MAP path (masked sky, anisotropic):
        input dtype float (pixel maps) → multiply by niv map → adjoint_synthesis → output alm
        operator maps (3, npix) → (3, nalm), so it is NOT square.
        The correct adjoint pairing is:
            <N⁻¹ x_map, y_alm>_alm = <x_map, (N⁻¹)† y_alm>_pixel
        where the pixel inner product is a flat dot product (apply_weights=False).
        (N⁻¹)† y_alm is: synthesis(y_alm) then multiply by niv — i.e. the transpose
        of [multiply niv → adjoint_synthesis].
    """

    def _make_op(self, tmpdir, geomlib=None):
        nlev = {'T': 2.0, 'P': np.sqrt(2) * 2.0}
        bl   = gauss_beam(1.0 / 180 / 60 * np.pi, lmax=LMAX)
        geomlib = geomlib or make_geomlib()
        return operator.InverseNoiseVariance(
            nlev             = nlev,
            lm_max           = LM_MAX,
            niv_desc         = {'t': np.array([1.0]), 'e': np.array([1.0]), 'b': np.array([1.0])},
            geom_lib         = geomlib,
            geominfo         = ('thingauss', {'lmax': LMAX + 300, 'smax': 3}),
            transferfunction = [bl, bl, bl],
            libdir           = tmpdir,
            sht_tr           = SHT_TR,
            filtering_type   = 'isotropic',
            data_key         = 'p',
            noise_model      = NoiseModel(('healpix', {'nside': 512}), nlev),   # homogeneous full sky: N^-1 is a constant per pixel
        ), geomlib

    # ── ALM path (full sky, isotropic) ───────────────────────────────────────

    def test_alm_path_adjoint(self):
        """ALM path: self-adjoint diagonal harmonic filter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            op, _ = self._make_op(tmpdir)
            errs = []
            for _ in range(3):
                x, y = rand_alms(), rand_alms()
                Bx  = op.act(x.copy(), adjoint=False)
                BTy = op.act(y.copy(), adjoint=True)
                err = rel_error(inner(Bx, y), inner(x, BTy))
                errs.append(err)
                self.assertLess(err, 1e-12, f"alm path rel_error={err:.2e}")
            record('InvNoiseVar adjoint (alm path)', max(errs), 1e-12, max(errs) < 1e-12)

    def test_alm_path_self_adjoint(self):
        """ALM path: for real transfer function N⁻¹ = (N⁻¹)†."""
        with tempfile.TemporaryDirectory() as tmpdir:
            op, _ = self._make_op(tmpdir)
            x = rand_alms()
            Bx  = op.act(x.copy(), adjoint=False)
            BTx = op.act(x.copy(), adjoint=True)
            diff = np.max(np.abs(Bx - BTx))
            self.assertLess(diff, 1e-14, f"max|Bx - B†x|={diff:.2e}")

    # ── MAP path (masked sky, anisotropic) ───────────────────────────────────

    def test_map_path_adjoint(self):
        """MAP path: (3,npix) float → (3,nalm) complex.

        Forward:  x_map  →  niv * x_map  →  adjoint_synthesis  →  y_alm
        Adjoint:  y_alm  →  synthesis    →  niv * result        →  x_map

        Inner product pairing (apply_weights=False):
            <N⁻¹ x, y>_alm  ==  <x, (N⁻¹)† y>_pixel
        where pixel inner product is flat np.dot.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            op, geomlib = self._make_op(tmpdir)
            npix = geomlib.npix()
            errs = []
            for t in range(3):
                # x lives in pixel space (float), y lives in alm space (complex)
                x_map = np.array([
                    RNG.standard_normal(npix),  # T map
                    RNG.standard_normal(npix),  # Q map
                    RNG.standard_normal(npix),  # U map
                ], dtype=np.float64)
                y_alm = rand_alms()

                # Forward: map → alm
                Bx_alm = op.act(x_map.copy(), adjoint=False)

                # Adjoint: alm → map
                # (N⁻¹)†: synthesis then multiply by niv
                # T: spin-0 synthesis
                t_map = geomlib.synthesis(
                    np.atleast_2d(y_alm[0]), 0, LMAX, LMAX, SHT_TR)[0]
                t_map *= op.niv_t
                # Q,U: spin-2 synthesis
                qu_map = geomlib.synthesis(
                    y_alm[1:], 2, LMAX, LMAX, SHT_TR)
                qu_map *= op.niv_p[0]
                BTy_map = np.array([t_map, qu_map[0], qu_map[1]])

                # <N⁻¹ x, y>_alm  (alm inner product)
                lhs = inner(Bx_alm, y_alm)
                # <x, (N⁻¹)† y>_pixel  (flat dot product, apply_weights=False)
                rhs = float(np.sum(x_map * BTy_map))

                err = rel_error(lhs, rhs)
                errs.append(err)
                self.assertLess(err, 1e-12,
                    f"map path test {t}: rel_error={err:.2e}")
            record('InvNoiseVar adjoint (map path)', max(errs), 1e-12, max(errs) < 1e-12)


class TestBirefringenceAdjoint(unittest.TestCase):
    """Birefringence F: pixel-space rotation by 2β, F† the rotation by -2β."""

    def test_adjoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            op = make_birefringence_op(tmpdir)
            check_adjoint(self, lambda x: op.act(x, adjoint=False), lambda y: op.act(y, adjoint=True),
                          LMAX, LMAX, 'Birefringence adjoint')

    def test_near_isometry(self, tol=1e-4):
        """A rotation preserves the norm in map space: ||Fx|| ≈ ||x||, up to the power the rotation moves
        above the band limit (of order the rotation variance, ~1e-6 here). Needs real m = 0 alms (see rand_alms)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            op = make_birefringence_op(tmpdir)
            x  = rand_alms()
            x[0] = 0.   # T is not rotated
            Fx = op.act(x.copy(), adjoint=False)
            err = abs(inner(Fx, Fx) / inner(x, x) - 1.)
            record('Birefringence near-isometry', err, tol, err < tol)
            self.assertLess(err, tol, f"||Fx||^2/||x||^2 - 1 = {err:.2e}")


class TestLensingAdjoint(unittest.TestCase):
    """Lensing D: curved-sky remapping, forward unlensed band -> data band, adjoint back."""

    def test_adjoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            op = make_lensing_op(tmpdir)
            check_adjoint(self, lambda x: op.act(x, adjoint=False, out_sht_mode='STANDARD'),
                          lambda y: op.act(y, adjoint=True, backwards=True, out_sht_mode='STANDARD'),
                          LMAX, LMAX, 'Lensing adjoint')

    def test_adjoint_two_bands(self):
        """unlensed band LPRI > data band LSKY: forward LPRI -> LSKY, adjoint LSKY -> LPRI"""
        set_bands((LSKY, LSKY), (LPRI, LPRI), LM_MAX)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                op = make_lensing_op(tmpdir, lm_max_in=(LPRI, LPRI), lm_max_out=(LSKY, LSKY))
                check_adjoint(self, lambda x: op.act(x, adjoint=False, out_sht_mode='STANDARD'),
                              lambda y: op.act(y, adjoint=True, backwards=True, out_sht_mode='STANDARD'),
                              LPRI, LSKY, f'Lensing adjoint, two bands ({LPRI} -> {LSKY})')
        finally:
            set_bands()


class TestSecondaryAdjoint(unittest.TestCase):
    """Secondary: chain of Birefringence and Lensing, applied left to right; the adjoint reverses the order.

    'birefringence_first' is the data model of the joint analysis (rotate, then lens): the rotation acts on
    the unlensed band. 'lensing_first' (lens, then rotate) is the order of the B-mode template, with the map
    hand-off from lensing to birefringence on the forward path.
    """

    def _check(self, order, lin, lout):
        with tempfile.TemporaryDirectory() as tmpdir:
            lens_op = make_lensing_op(tmpdir, lm_max_in=(lin, lin), lm_max_out=(lout, lout))
            if order == 'birefringence_first':
                ops = [make_birefringence_op(tmpdir, lm_max=(lin, lin)), lens_op]
            else:
                ops = [lens_op, make_birefringence_op(tmpdir, lm_max=(lout, lout))]
            sec_op = operator.Secondary(ops)
            bands = 'one band' if lin == lout else f'two bands ({lin} -> {lout})'
            check_adjoint(self, lambda x: sec_op.act(x, adjoint=False, out_sht_mode='STANDARD'),
                          lambda y: sec_op.act(y, adjoint=True, out_sht_mode='STANDARD'),
                          lin, lout, f'Secondary {order.replace("_", " ")}, {bands}')

    # lensing first: map hand-off lensing -> birefringence on the forward path, birefringence -> lensing on the adjoint path
    # (before the fix the adjoint went through alms: asymmetry 5e-5 with one band, 5e-3 with two bands)
    def test_lensing_first(self):
        self._check('lensing_first', LMAX, LMAX)

    def test_birefringence_first(self):
        self._check('birefringence_first', LMAX, LMAX)

    def test_lensing_first_two_bands(self):
        set_bands((LSKY, LSKY), (LPRI, LPRI), LM_MAX)
        try:
            self._check('lensing_first', LPRI, LSKY)
        finally:
            set_bands()

    def test_birefringence_first_two_bands(self):
        set_bands((LSKY, LSKY), (LPRI, LPRI), LM_MAX)
        try:
            self._check('birefringence_first', LPRI, LSKY)
        finally:
            set_bands()


class TestSummary(unittest.TestCase):
    """Prints a summary table of all adjoint test results.
    Must run last — depends on _results populated by other tests.
    """

    def test_zzz_summary(self):
        """zzz prefix ensures this runs last in alphabetical test ordering."""
        GREEN = "\033[32m"
        RED   = "\033[31m"
        RESET = "\033[0m"
        BOLD  = "\033[1m"

        print(f"{BOLD}{'='*80}")
        print(f"  Adjoint test summary  (lmax={LMAX}, two bands: {LPRI} -> {LSKY})")
        print(f"{'='*80}{RESET}")
        print(f"  {'Operator':<58} {'Rel. error':>12}  {'Tol':>10}  Status")
        print(f"  {'-'*78}")

        all_passed = True
        for name, err, tol, passed in _results:
            status = f"{GREEN}PASS{RESET}" if passed else f"{RED}FAIL{RESET}"
            if not passed:
                all_passed = False
            print(f"  {name:<58} {err:>12.2e}  {tol:>10.2e}  {status}")

        print(f"  {'-'*78}")
        overall = f"{GREEN}All passed{RESET}" if all_passed else f"{RED}Some FAILED{RESET}"
        print(f"  Overall: {overall}")
        print(f"{BOLD}{'='*80}{RESET}")


if __name__ == '__main__':
    unittest.main()
