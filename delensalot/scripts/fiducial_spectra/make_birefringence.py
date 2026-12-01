"""Scale-invariant birefringence spectrum: L(L+1) C_L / 2pi = A_CB for L >= Lmin, zero below.

    python scripts/fiducial_spectra/make_birefringence.py --A_CB 1e-7 --lmax 7000
writes delensalot/data/cls/secondaries/birefringence_scaleinv_ACB<A_CB>.dat (add-on convention, see utility/fiducial_spectra.py).
L = 0 is the isotropic angle alpha_0: a parameter, never part of this spectrum.
"""
import argparse
from os.path import join as opj
import numpy as np

def scale_invariant(A_CB, lmax, Lmin=1):
    L = np.arange(lmax + 1, dtype=float)
    cl = np.zeros(lmax + 1)
    cl[Lmin:] = 2 * np.pi * A_CB / (L[Lmin:] * (L[Lmin:] + 1))
    return cl

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--A_CB', type=float, default=1e-7)
    p.add_argument('--lmax', type=int, default=7000)
    p.add_argument('--Lmin', type=int, default=1)
    a = p.parse_args()
    from delensalot.utility import fiducial_spectra as spectra
    fn = opj(spectra.SPECTRA_DIR, 'secondaries', f'birefringence_scaleinv_ACB{a.A_CB:g}.dat')
    spectra.write_addon(fn, 'birefringence', {'ff': scale_invariant(a.A_CB, a.lmax, a.Lmin)}, source=f'delensalot/scripts/fiducial_spectra/make_birefringence.py --A_CB {a.A_CB:g} --lmax {a.lmax} --Lmin {a.Lmin}', model='scale-invariant')
    print('written', fn)