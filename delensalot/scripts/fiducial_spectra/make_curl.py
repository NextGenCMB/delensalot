"""Post-Born field-rotation (curl) spectrum C_L^ww of a CAMB run: camb.postborn.get_field_rotation_power
(arXiv:1605.05662, lowest Limber), written in the add-on convention with '# cosmology: <camb set>'.

    python delensalot/scripts/fiducial_spectra/make_curl.py --camb FFP10_wdipole --lmax 7000

writes delensalot/data/cls/secondaries/curl_postborn_<camb>.dat (add-on convention, see utility/fiducial_spectra.py).
The cosmology is read from the 'ini' entry of data/cls/sets/<camb>.set.
CAMB is sampled beyond lmax (no extrapolation); cubic interpolation in log L - log D_L. Requires camb.
"""
import argparse
from os.path import join as opj
import numpy as np
from scipy.interpolate import interp1d


def curl_spectrum(params_ini, lmax_out=7000):
    """D_L = [L(L+1)]^2 C_L^ww / 2pi (CAMB's PP convention) for L = 0..lmax_out; zero at L = 0, 1"""
    import camb
    from camb.postborn import get_field_rotation_power
    pars = camb.read_ini(params_ini)
    lmax_calc = 2 * lmax_out + 2000                            # NOTE CAMB samples the output L only up to lmax_calc // 2
    lsamp, dl = get_field_rotation_power(pars, kmax=100, lmax=lmax_calc, non_linear=True)
    assert lsamp[-1] >= lmax_out, f'CAMB sampling ends at L = {lsamp[-1]} < lmax = {lmax_out}'
    L = np.arange(lmax_out + 1)
    out = np.zeros(lmax_out + 1)
    out[2:] = np.exp(interp1d(np.log(lsamp), np.log(dl), kind='cubic')(np.log(L[2:])))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--camb', default='FFP10_wdipole', help='CAMB set (data/cls/sets/<camb>.set) whose params.ini is used')
    p.add_argument('--lmax', type=int, default=7000, help='maximum L written')
    a = p.parse_args()

    from delensalot.utility import fiducial_spectra as spectra
    ini = opj(spectra.SPECTRA_DIR, spectra._read_kv(opj(spectra.SETS_DIR, f'{a.camb}.set'))['ini'])
    D = curl_spectrum(ini, a.lmax)

    L = np.arange(a.lmax + 1)
    cl = np.zeros_like(D)
    cl[1:] = D[1:] / spectra.camb_weight('ww', L[1:])         # raw C_L; write_addon applies the CAMB weight again

    fn = opj(spectra.SPECTRA_DIR, 'secondaries', f'curl_postborn_{a.camb}.dat')
    spectra.write_addon(fn, 'lensing', {'ww': cl},
                        source=f'delensalot/scripts/fiducial_spectra/make_curl.py --camb {a.camb} --lmax {a.lmax}',
                        model='post-Born field rotation, lowest Limber (arXiv:1605.05662)', cosmology=a.camb)
    print('written', fn)
