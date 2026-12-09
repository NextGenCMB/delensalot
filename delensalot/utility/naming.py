"""naming.py: one place for all delensalot directory names (simulations and analysis).

Names are built from input parameters only and may round (human-readable, short).
The exact parameters of a data directory are recorded in its data.info and checked on reuse,
so a lossy name can never silently point to data generated with different parameters.
"""
import os, hashlib, datetime
from os.path import join as opj
import numpy as np

INFO_FN = 'data.info'


# ---------- name segments (human-readable, may round) ----------
def fmt(x):
    """compact, filesystem-safe string for a name segment"""
    if isinstance(x, (bool, np.bool_)):
        return str(int(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return f'{float(x):.4g}'
    if isinstance(x, (list, tuple, np.ndarray)):
        return '-'.join(fmt(v) for v in x)
    return ''.join(c for c in str(x) if c.isalnum() or c in '.-_+')

def seg(key, val):
    return f'{key}{fmt(val)}'

def join_segs(*segs):
    return '__'.join(s for s in segs if s)

def geom_seg(geominfo):
    name, kw = geominfo
    if name == 'healpix':
        return seg('nside', kw['nside'])
    if name == 'thingauss':
        return seg('tg', kw['lmax'])
    return join_segs(fmt(name), *(seg(k, v) for k, v in sorted(kw.items())))

def band_seg(lm_max):
    return seg('lmax', lm_max[0] if lm_max[0] == lm_max[1] else lm_max)


# ---------- directory levels ----------
def sim_root():
    return opj(os.environ['SCRATCH'], 'delensalot_simulation')

def sim_chain_dir(libdir_suffix):
    return opj(sim_root(), libdir_suffix)

def noise_phase_dir(libdir_suffix, geominfo):
    # NOTE phases are unit variance: geometry only, no nlev
    return opj(sim_chain_dir(libdir_suffix), join_segs('phas', geom_seg(geominfo)))

def sim_sky_dir(libdir_suffix, components, spectra_tag, lm_max_sky, remap_geominfo, fixed_secondary_seed=None):
    """components: {sec: [comps]} in chain order, e.g. {'birefringence': ['f'], 'lensing': ['p', 'w']} -> f-pw;
    spectra_tag: fiducial_spectra.spectra_tag(fid_info), e.g. FFP10_wdipole+curl_postborn_FFP10+birefringence_scaleinv_ACB1e-07"""
    name = join_segs(
        '-'.join(''.join(c) for c in components.values()),
        'cls-' + fmt(spectra_tag),
        band_seg(lm_max_sky),
        geom_seg(remap_geominfo),
        seg('secseed', fixed_secondary_seed) if fixed_secondary_seed is not None else '')
    return opj(sim_chain_dir(libdir_suffix), name)

def sim_obs_dir(sky_dir, nlev, transfunction_label, geominfo, rhits_hash=None):
    """rhits_hash: content hash of the relative-hits map (inhomogeneous noise), None for uniform noise"""
    name = join_segs(
        seg('nlev', [f'{k}{fmt(v)}' for k, v in sorted(nlev.items())]),
        seg('tf', transfunction_label),
        geom_seg(geominfo),
        seg('rhits', rhits_hash) if rhits_hash else '')
    return opj(sky_dir, name)

def analysis_dir(TEMP_suffix, datawith=None, OBD=False):
    suffix = TEMP_suffix if isinstance(TEMP_suffix, str) and TEMP_suffix else 'default'
    tail = '_OBD' if OBD else ('_datawith_' + datawith if datawith else '_unspecified_data')
    return opj(os.environ['SCRATCH'], 'delensalot_analysis', suffix + tail)


# ---------- data.info (exact, human-readable) ----------
def content_hash(x, n=8):
    """sha256 of a file's bytes (path) or of an array's bytes, never of str(array)"""
    if isinstance(x, str):
        with open(x, 'rb') as f:
            b = f.read()
    else:
        b = np.ascontiguousarray(x).tobytes()
    return hashlib.sha256(b).hexdigest()[:n]

def exact(x):
    """full-precision value string; written and compared as is"""
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return repr(float(x))
    if isinstance(x, np.ndarray) and x.size > 8:
        return f'array, len {x.size}, sha256 {content_hash(x)}'
    if isinstance(x, dict):
        return '; '.join(f'{k}: {exact(v)}' for k, v in sorted(x.items()))
    if isinstance(x, (list, tuple, np.ndarray)):
        return ', '.join(exact(v) for v in x)
    return str(x)

def _flatten(d, prefix=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f'{prefix}{k}.'))
        else:
            out[f'{prefix}{k}'] = v
    return out

def _render(level, params):
    flat = {'level': level, **_flatten(params)}
    return {k: exact(v) for k, v in flat.items()}

def write_info(libdir, level, params):
    vals = _render(level, params)
    w = max(len(k) for k in vals)
    lines = [f'# delensalot {INFO_FN}: parameters that define the data in this directory',
             f'# written {datetime.datetime.now():%Y-%m-%d %H:%M}, do not edit',
             f'{"level":<{w}} = {vals.pop("level")}']
    lines += [f'{k:<{w}} = {v}' for k, v in sorted(vals.items())]
    with open(opj(libdir, INFO_FN), 'w') as f:
        f.write('\n'.join(lines) + '\n')

def read_info(libdir):
    out = {}
    with open(opj(libdir, INFO_FN)) as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                k, v = line.split(' = ', 1)
                out[k.strip()] = v.strip()
    return out

def check_info(libdir, level, params):
    """write data.info if new, else compare exactly; raise with a readable diff on mismatch"""
    if not os.path.isfile(opj(libdir, INFO_FN)):
        os.makedirs(libdir, exist_ok=True)
        write_info(libdir, level, params)
        return
    stored, requested = read_info(libdir), _render(level, params)
    diff = [f'  {k}: stored {stored.get(k, "<missing>")}, requested {requested.get(k, "<missing>")}'
            for k in sorted(set(stored) | set(requested)) if stored.get(k) != requested.get(k)]
    if diff:
        raise RuntimeError(f'{INFO_FN} mismatch in {libdir}:\n' + '\n'.join(diff))