"""fiducial_spectra.py: one loader for all power spectra.

data/cls/<CAMB files>         untouched, at their usual paths
data/cls/sets/<name>.set      one CAMB run: which file plays which role (paths relative to data/cls)
    unl  = ..._lenspotentialCls.dat    tt ee bb te pp pt pe
    len  = ..._lensedCls.dat           tt ee bb te
    grad = ..._gradlensedCls.dat       tt ee bb te   (optional)
  derived set: 'base = <name>' plus only the roles it replaces.
data/cls/secondaries/<file>   add-on files, one physical quantity per file. Two kinds:
    spectrum (default)          a power spectrum C_L, CAMB convention, L from 1       -> returned in 'sec'
    value ('# kind: value')     a fixed number at L = 0, e.g. alpha0 in rad            -> returned in 'values'
"""
import os
from os.path import join as opj
import numpy as np

import delensalot
from delensalot.utils import camb_clfile
from delensalot.utility import naming

SPECTRA_DIR = opj(os.path.dirname(delensalot.__file__), 'data', 'cls')
SETS_DIR = opj(SPECTRA_DIR, 'sets')
CAMB_ROLES = ('unl', 'len', 'grad')


def _read_kv(fn):
    out = {}
    with open(fn) as f:
        for line in f:
            if '=' in line and not line.lstrip().startswith('#'):
                k, v = line.split('=', 1)
                out[k.strip()] = v.strip()
    return out


# ---------- CAMB sets ----------
def camb_set_files(name):
    """{role: path} from data/cls/sets/<name>.set (or an absolute path to a .set file).
    A derived set names its base ('base = <set>') and lists only the roles it changes."""
    fn = name if os.path.isabs(name) else opj(SETS_DIR, name + '.set')
    assert os.path.isfile(fn), f"CAMB set '{name}' not found at {fn}"
    kv = _read_kv(fn)
    files = {role: (p if os.path.isabs(p) else opj(SPECTRA_DIR, p)) for role, p in kv.items() if role in CAMB_ROLES}
    for role, p in files.items():
        assert os.path.isfile(p), f"{fn}: '{role}' points to {p}, which does not exist"
    if 'base' in kv:
        return {**camb_set_files(kv['base']), **files}
    assert 'unl' in files and 'len' in files, f"{fn} needs at least 'unl' and 'len'"
    return files


# CAMB weights generalised: each field carries a factor, a cross XY is weighted by f_X f_Y / 2pi.
# T, E, B, F (birefringence angle): sqrt(L(L+1));  P, W (lensing potential, curl): L(L+1).
# -> TT, EE, FF: L(L+1)/2pi, PP, WW: [L(L+1)]^2/2pi, TP: [L(L+1)]^{3/2}/2pi (all as CAMB). Scale-invariant FF = A_CB.
_FIELD_POWER = {'t': 0.5, 'e': 0.5, 'b': 0.5, 'f': 0.5, 'p': 1., 'w': 1.}

def camb_weight(key, L):
    """weight w(L) with D_L = w(L) C_L, for a two-letter key like 'ff', 'ww', 'fp'"""
    L = np.asarray(L, dtype=float)
    return (L * (L + 1.)) ** (_FIELD_POWER[key[0]] + _FIELD_POWER[key[1]]) / (2 * np.pi)


def read_addon(fn):
    """-> (meta, {key: C_L from L = 0}). CAMB convention in the file (weighted D_L, header '# L FF ...', L from 1 or 2);
    returned as raw C_L like camb_clfile, zero below the first L in the file."""
    meta, cols = {}, None
    with open(fn) as f:
        for line in f:
            if not line.startswith('#'):
                break
            body = line[1:].strip()
            if ':' in body:
                k, v = body.split(':', 1)
                meta[k.strip()] = v.strip()
            elif body.split() and body.split()[0] == 'L':
                cols = [c.lower() for c in body.split()[1:]]
    assert cols, f"{fn}: no column header ('# L FF ...')"
    assert 'secondary' in meta, f"{fn}: header needs '# secondary: <name>'"
    data = np.atleast_2d(np.loadtxt(fn))
    ell = data[:, 0].astype(int)
    if meta.get('kind') == 'value':   # NOTE fixed numbers at L = 0 (e.g. alpha0), returned raw as floats, not spectra
        assert ell.tolist() == [0], f"{fn}: a value file has exactly one row, L = 0"
        return meta, {c: float(data[0, i + 1]) for i, c in enumerate(cols)}
    assert ell[0] >= 1 and np.all(np.diff(ell) == 1), f"{fn}: L must be contiguous and start at 1 or 2 (CAMB convention)"
    out = {}
    for i, c in enumerate(cols):
        cl = np.zeros(ell[-1] + 1)
        cl[ell] = data[:, i + 1] / camb_weight(c, ell)
        out[c] = cl
    return meta, out


def write_addon(fn, secondary, cols, source, Lmin=1, **meta):
    """write an add-on spectrum file in CAMB convention. cols: {key: raw C_L from L = 0} (like camb_clfile returns);
    written as D_L = camb_weight(key, L) C_L from L = Lmin, header '# L FF ...'."""
    lmax = max(len(c) for c in cols.values()) - 1
    L = np.arange(Lmin, lmax + 1)
    data = [L] + [np.pad(np.asarray(c, dtype=float), (0, lmax + 1 - len(c)))[Lmin:] * camb_weight(k, L) for k, c in cols.items()]
    hdr = '\n'.join([f'secondary: {secondary}', *[f'{k}: {v}' for k, v in meta.items()],
                     'convention: CAMB, D_L = w(L) C_L, w = f_X f_Y / 2pi with f = sqrt(L(L+1)) for T E B F, L(L+1) for P W',
                     f'source: {source}', 'L ' + ' '.join(k.upper() for k in cols)])
    np.savetxt(fn, np.column_stack(data), fmt=['%d'] + ['%.10e'] * len(cols), header=hdr, comments='# ')

def write_value(fn, secondary, values, source, **meta):
    """write a value file: fixed numbers at L = 0 (e.g. alpha0 in rad), not a spectrum; read back raw by read_addon"""
    hdr = '\n'.join([f'secondary: {secondary}', 'kind: value', *[f'{k}: {v}' for k, v in meta.items()],
                     'convention: raw value at L = 0, not a spectrum (CAMB weights vanish at L = 0)',
                     f'source: {source}', 'L ' + ' '.join(k.upper() for k in values)])
    np.savetxt(fn, np.array([[0, *values.values()]]), fmt=['%d'] + ['%.10e'] * len(values), header=hdr, comments='# ')


def spectra_tag(fid_info):
    """readable name of a fid_info for directory names: <camb set>+<add-on stem>+... in config order"""
    stems = [os.path.splitext(os.path.basename(f))[0]
             for sec, comps in fid_info.items() if sec != 'camb'
             for fns in comps.values() for f in ([fns] if isinstance(fns, str) else fns)]
    return '+'.join([fid_info['camb'], *stems])

# ---------- the one loader ----------
def load_spectra(spec):
    """spec = {'camb': <set>, <secondary>: {<comp*2>: <add-on file>}, ...}
    

    Returns {'unl': {...}, 'len': {...}, ['grad': {...}], 'sec': {secondary: {comp*2: C_L}}, 'files': {relpath: sha8}}, 'values': {secondary: {key: float}}
    pp (and pt, pe) come from the CAMB set as lensing; every other secondary spectrum from an add-on file.
    Hard error on a key defined twice; crosses only if a file provides them."""
    spec = dict(spec)
    camb = spec.pop('camb')
    out, files, values = {}, {}, {}
    for role, fn in camb_set_files(camb).items():
        out[role] = camb_clfile(fn)
        files[os.path.relpath(fn, SPECTRA_DIR)] = naming.content_hash(fn)
    sec = {'lensing': {k: out['unl'][k] for k in ('pp', 'pt', 'pe') if k in out['unl']}}
    for secondary, comps in spec.items():
        for key, fns in comps.items():
            fns = [fns] if isinstance(fns, str) else list(fns)
            d = sec.setdefault(secondary, {})
            for i, fn in enumerate(fns):
                path = fn if os.path.isabs(fn) else opj(SPECTRA_DIR, 'secondaries', fn)
                meta, cols = read_addon(path)
                assert meta['secondary'] == secondary, f"{fn} declares secondary '{meta['secondary']}', config uses it as '{secondary}'"
                assert meta.get('cosmology', camb) == camb, f"{fn} was computed for cosmology '{meta['cosmology']}', fid_info uses CAMB set '{camb}'"
                assert key in cols, f"{fn} has no column '{key}' (has {list(cols)})"
                if meta.get('kind') == 'value':   # NOTE a fixed number (e.g. alpha0): goes to 'values', never mixed into the spectra
                    assert len(fns) == 1, f"{secondary}.{key}: a value cannot be summed"
                    assert key not in values.get(secondary, {}), f"{secondary}.{key} defined twice ({fn})"
                    values.setdefault(secondary, {})[key] = cols[key]
                elif len(fns) > 1:   # NOTE independent sources of the same field add in power; only the requested column
                    if i == 0:
                        assert key not in d, f"{secondary}.{key} defined twice ({fn})"
                        d[key] = np.zeros(0)
                    n = max(d[key].size, cols[key].size)
                    d[key] = np.pad(d[key], (0, n - d[key].size)) + np.pad(cols[key], (0, n - cols[key].size))
                else:
                    for c, cl in cols.items():
                        assert c not in d, f"{secondary}.{c} defined twice ({fn})"
                        d[c] = cl
                files[os.path.relpath(path, SPECTRA_DIR)] = naming.content_hash(path)
    out['sec'], out['files'], out['values'] = sec, files, values
    return out

def cut_CLfids(sec_cls, analysis_secondary, Lmin):
    """{sec: {comp*2: C_L, zero below Lmin[comp]}} for the analysed secondaries and components"""
    out = {}
    for sec, info in analysis_secondary.items():
        out[sec] = {}
        for comp in info['component']:
            assert sec in sec_cls and comp * 2 in sec_cls[sec], f"fid_info has no spectrum for {sec}.{comp * 2}"
            cl = sec_cls[sec][comp * 2]
            out[sec][comp * 2] = np.where(np.arange(len(cl)) < Lmin[comp], 0., cl)
    return out