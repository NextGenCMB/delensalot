import logging, os, json
log = logging.getLogger(__name__)
from logdecorator import log_on_start, log_on_end

import numpy as np

from delensalot.core import cachers
from delensalot.core.MAP import field as MAP_field, bfgs
from delensalot.core.MAP.context import get_computation_context

from delensalot.utils import cli
from delensalot.utility.utils_hp import Alm, almxfl, alm2cl

class nrstep(object):
    def __init__(self, lmax_qlm:int, mmax_qlm:int, val=1.):
        self.lmax_qlm = lmax_qlm
        self.mmax_qlm = mmax_qlm
        self.val = val

    def steplen(self, itr, incrnorm):
        return self.val

    def build_incr(self, incrlm, itr):
        return incrlm * self.val

class harmonicbump(nrstep):
    def __init__(self, lmax_qlm, mmax_qlm, xa=400, xb=1500, a=0.5, b=0.499, scale=50, flt=None):
        """Harmonic bumpy step that were useful for s06b and s08b

        """
        super().__init__(lmax_qlm, mmax_qlm)
        filt = np.ones(self.lmax_qlm + 1, dtype=float)
        if flt is not None:
            filt[:min(len(flt), lmax_qlm+1)] = flt[:min(len(flt), lmax_qlm+1)]
        self.scale = scale
        self.bump_params = (xa, xb, a, b)
        self.filt = filt

    def steplen(self, itr, incrnorm):
        xa, xb, a, b = self.bump_params
        return self.bp(np.arange(self.lmax_qlm + 1),xa, a, xb, b, scale=self.scale)


    def build_incr(self, incrlm, itr):
        fl = self.steplen(itr, incrlm)
        almxfl(incrlm, fl * self.filt, self.mmax_qlm, True)
        return incrlm

    @staticmethod
    def bp(x, xa, a, xb, b, scale=50):
            """Bump function with f(xa) = a and f(xb) = b exactly, transition at the midpoint over scale; flat beyond.
            """
            if a == b:
                return np.full(np.shape(x), float(a))
            x0 = (xa + xb) * 0.5
            r = lambda x_: np.arctan((np.asarray(x_, dtype=float) - x0) / scale)
            f = a + (r(x) - r(xa)) * (b - a) / (r(xb) - r(xa))
            return np.where(x <= xa, a, np.where(x >= xb, b, f))
            
# step length of the quasi-Newton update, per L: harmonicbump from a (at L <= xa) to b (at L >= xb). Main branch used a = 0.5.
STEPPER_DEFAULT = {
    'fullsky': {'a': 0.3, 'b': 0.299, 'xa': 400, 'xb': 1500, 'scale': 50},
    'masked':  {'a': 0.3, 'b': 0.299, 'xa': 400, 'xb': 1500, 'scale': 50},   # = full sky until a masked ramp is validated
}
STEPPER_KEYS = ('a', 'b', 'xa', 'xb', 'scale')

def _embed_alm(src, LM_src, LM_dst):
    """alm from layout LM_src = (lmax, mmax) into layout LM_dst; zeros where the source has no (l, m)"""
    out = np.zeros(Alm.getsize(*LM_dst), dtype=complex)
    lmax, mmax = min(LM_src[0], LM_dst[0]), min(LM_src[1], LM_dst[1])
    for m in range(mmax + 1):
        out[Alm.getidx(LM_dst[0], m, m):Alm.getidx(LM_dst[0], lmax, m) + 1] = src[Alm.getidx(LM_src[0], m, m):Alm.getidx(LM_src[0], lmax, m) + 1]
    return out

def load_null_file(fn):
    """null-direction file: {'<secondary>.<component>': (V (n_dir, alm size), (Lmax, Mmax))}, meta (dict)"""
    z = np.load(fn, allow_pickle=False)
    comps = {str(c): (z[f'v__{c}'], tuple(int(x) for x in z[f'LM__{c}'])) for c in z['components']}
    return comps, json.loads(str(z['meta'])) if 'meta' in z.files else {}

class Base:
    def __init__(self, gradient_lib, h0, bfgs_desc, libdir, sky_coverage, stepper_desc=None, null_desc=None):
        """stepper_desc: None (defaults above), or {'a':, 'b':, 'xa':, 'xb':, 'scale':} for all secondaries,
        optionally with per-secondary overrides, e.g. {'a': 1.0, 'b': 1.0, 'birefringence': {'a': 0.3}}.
        Per secondary also 'boost00': step length of the (L, M) = (0, 0) coefficient at iteration 1 only,
        e.g. {'a': 0.6, 'b': 0.6, 'birefringence': {'boost00': 1.0}} (first-step monopole boost).
        null_desc: None, or {'file': <null-direction npz>, 'n_dir': n (optional, default all)}: projected quasi-Newton,
        the directions are removed from the gradient, every new y and the step (see load_null_file for the format)."""
        self.ID = "curvature"
        self.gradient_lib = gradient_lib
        self.field = MAP_field.Curvature(
            {"ID": "curvature",
            "libdir": libdir,
            "fns": {'yk': f"diff_grad1d_simidx{{idx}}_{{idx2}}_it{{it}}m{{itm1}}",
                    'sk': f"incr_grad1d_simidx{{idx}}_{{idx2}}_it{{it}}m{{itm1}}",
            }})
        setting_fullsky = lambda sub: {'lmax_qlm': sub.LM_max[0], 'mmax_qlm': sub.LM_max[1], 'a': 0.3, 'b': 0.299, 'xa': 400, 'xb': 1500}
        # setting_fullsky = lambda sub: {'lmax_qlm': sub.LM_max[0], 'mmax_qlm': sub.LM_max[1], 'a': 0.5, 'b': 0.499, 'xa': 400, 'xb': 1500} # NOTE main branch setting
        setting_masked = lambda sub: {'lmax_qlm': sub.LM_max[0], 'mmax_qlm': sub.LM_max[1], 'a': 0.02, 'b': 0.399,'xa': 1, 'xb': 15}

        self.use_full_h0 = True

        # Build flat component layout (exact order of concatenation)
        self.comp_slices = []
        offset = 0

        for sub in self.gradient_lib.subs:
            size = Alm.getsize(*sub.LM_max)
            for _ in sub.gfield.component:
                self.comp_slices.append((offset, offset + size, sub.LM_max))
                offset += size

        self.ncomp = len(self.comp_slices)
        self.h0 = h0
        if isinstance(self.h0, np.ndarray):
            assert self.h0.ndim == 3, "h0 must have shape (Ncomp, Ncomp, L)"
            assert self.h0.shape[0] == self.ncomp
            assert self.h0.shape[1] == self.ncomp

            self.h0_lmax = self.h0.shape[-1] - 1
            self.h0_mmax = self.comp_slices[0][2][1]

            # Precompute inverse per L for B0
            self.b0 = self._pinv_per_L(self.h0, rcond=1e-12)
        else:
            self.b0 = None


        self.h0 = h0
        bfgs_desc.update({"applyH0k": self.applyH0k, "applyB0k": self.applyB0k})
        bfgs_desc.update({'cacher': cachers.cacher_npy(self.field.libdir)})
        subs_layout = []
        for sub in self.gradient_lib.subs:
            for compi, comp in enumerate(sub.gfield.component):
                subs_layout.append(sub.LM_max)
        bfgs_desc.update({'subs_layout': subs_layout})
        self.bfgs_h = bfgs.BFGSHessian(self.h0, **bfgs_desc)
        
        self.stepper, self.boost00 = {}, {}
        for sub in self.gradient_lib.subs:
            d = dict(STEPPER_DEFAULT['masked' if sky_coverage == 'masked' else 'fullsky'])
            if stepper_desc is not None:
                d.update({k: v for k, v in stepper_desc.items() if k in STEPPER_KEYS})
                d.update(stepper_desc.get(sub.ID, {}))
            self.boost00[sub.ID] = d.pop('boost00', None)
            self.stepper[sub.ID] = harmonicbump(sub.LM_max[0], sub.LM_max[1], **d)
            log.info(f'stepper {sub.ID}: {d}' + (f', boost00 {self.boost00[sub.ID]} at iteration 1' if self.boost00[sub.ID] is not None else ''))

        self.iprior_list = np.diagonal(self.gradient_lib.ipriormatrix).T
        self.dot_op = bfgs_desc.get('dot_op', np.sum)

        # NOTE null directions: embedded into this run's layout by component name, orthonormalised in the BFGS dot product
        self.null_V = []
        if null_desc is not None:
            comps, meta = load_null_file(null_desc['file'])
            names = [f'{sub.ID}.{comp}' for sub in self.gradient_lib.subs for comp in sub.gfield.component]
            n_dir = null_desc.get('n_dir', None) or min(V.shape[0] for V, _ in comps.values())
            for j in range(n_dir):
                v = np.zeros(self.comp_slices[-1][1], dtype=complex)
                for name, (a, b, LM) in zip(names, self.comp_slices):
                    if name in comps:
                        v[a:b] = _embed_alm(comps[name][0][j], comps[name][1], LM)
                for u in self.null_V:
                    v = v - u * self.bfgs_h.dot_op(u, v)
                self.null_V.append(v / np.sqrt(self.bfgs_h.dot_op(v, v)))
            dropped = [c for c in comps if c not in names]
            log.info(f"null: {n_dir} directions from {os.path.basename(null_desc['file'])}, components {[c for c in names if c in comps]}" + (f", not in this run: {dropped}" if dropped else '') + f", meta {meta}")

    def _pinv_per_L(self, A3, rcond=1e-12):

    def _pinv_per_L(self, A3, rcond=1e-12):
        n = A3.shape[0]
        Lmax = A3.shape[-1] - 1
        B3 = np.zeros_like(A3)
        for L in range(Lmax + 1):
            B3[:, :, L] = np.linalg.pinv(A3[:, :, L], rcond=rcond)
        return B3


    def add_svector(self, incr, it):
        self.field.cache(incr, it=it, type='sk')


    def _project(self, x):
        """P x = x - sum_j v_j <v_j, x> (orthonormal v_j); identity without null directions"""
        for v in self.null_V:
            x = x - v * self.bfgs_h.dot_op(v, x)
        return x


    def add_yvector(self, gtot, gprev, it):
        gtot, gprev = self._project(gtot), self._project(gprev)
        self.field.cache(gtot-gprev, it=it, type='yk')


    def step(self, klms, it=0):
        N = 0
        for sub in self.gradient_lib.subs:
            for compi, comp in enumerate(sub.gfield.component):
                size = Alm.getsize(*sub.LM_max)
                klms[N:N+size] = self.stepper[sub.ID].build_incr(klms[N:N+size], it)
                s00 = self.boost00.get(sub.ID)
                if s00 is not None and it == 1:     # NOTE first-step monopole boost: step length s00 for (L, M) = (0, 0), iteration 1 only
                    st = self.stepper[sub.ID]
                    klms[N] *= s00 / (st.steplen(it, None)[0] * st.filt[0])
                N += size
        if self.null_V:
            klms[:] = self._project(klms)     # NOTE in place: get_increment caches the array it passed in
        return klms


    def get_increment(self, gtot, it):
        if self.null_V:
            log.info(f'null it {it}: gradient along v = {[float(np.real(self.bfgs_h.dot_op(v, gtot))) for v in self.null_V]}')
            gtot = self._project(gtot)
        ctx, isnew = get_computation_context()
        idx, idx2 = ctx.idx, ctx.idx2 or ctx.idx
        if not self.field.is_cached(it, 'sk'):
            for it_ in range(1,it):
                self.bfgs_h.add_ys(self.field.fns['yk'].format(idx=idx, idx2=idx2, it=it_+1, itm1=it_), self.field.fns['sk'].format(idx=idx, idx2=idx2, it=it_, itm1=it_-1), it_-1)
            gnew = self.bfgs_h.get_mHkgk(gtot, it-1)
            self.step(gnew, it)
            self.field.cache(gnew, it, 'sk')
        return self.field.get_field(it, 'sk')


    def grad2dict(self, grad):
        N = 0
        ret = {}
        for subs in self.gradient_lib.subs:
            ret.update({subs.ID:{}})
            for component in subs.gfield.component:
                siz = Alm.getsize(*subs.LM_max)
                ret[subs.ID][component] = grad[N:N+siz]
                N += siz
        return ret


    def applyH0k(self, grad_lm: np.ndarray, kr):
        H0 = self.h0
        ncomp = self.ncomp
        g_blocks = []
        for (a, b, _LM) in self.comp_slices:
            g_blocks.append(grad_lm[a:b])
        ret = np.empty_like(grad_lm)
        for i in range(ncomp):
            out = np.zeros_like(g_blocks[i])
            if self.use_full_h0:
                # --- full matrix ---
                for j in range(ncomp):
                    tmp = g_blocks[j].copy()
                    almxfl(tmp, H0[i, j], self.h0_mmax, True)
                    out += tmp
            else:
                # --- diagonal only ---
                tmp = g_blocks[i].copy()
                almxfl(tmp, H0[i, i], self.h0_mmax, True)
                out = tmp
            a, b, _ = self.comp_slices[i]
            ret[a:b] = out
        return ret


    def applyB0k(self, grad_lm: np.ndarray, kr):
        B0 = self.b0
        ncomp = self.ncomp
        g_blocks = []
        for (a, b, _LM) in self.comp_slices:
            g_blocks.append(grad_lm[a:b])
        ret = np.empty_like(grad_lm)
        for i in range(ncomp):
            out = np.zeros_like(g_blocks[i])

            if self.use_full_h0:
                for j in range(ncomp):
                    tmp = g_blocks[j].copy()
                    almxfl(tmp, B0[i, j], self.h0_mmax, True)
                    out += tmp
            else:
                tmp = g_blocks[i].copy()
                almxfl(tmp, B0[i, i], self.h0_mmax, True)
                out = tmp
            a, b, _ = self.comp_slices[i]
            ret[a:b] = out
        return ret


    
    def get_curvature(self, grad_tot, it, secondary=None, component=None, idx2=None):
        ctx, isnew = get_computation_context()
        idx, idx2 = ctx.idx, ctx.idx2 or ctx.idx
        for it_ in range(1,it):
            self.bfgs_h.add_ys(self.field.fns['yk'].format(idx=idx, idx2=idx2, it=it_+1, itm1=it_), self.field.fns['sk'].format(idx=idx, idx2=idx2, it=it_, itm1=it_-1), it_-1)
        return self.bfgs_h.get_curvature_spectra(grad_tot, it)


