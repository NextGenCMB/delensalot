"""Isotropic birefringence angle alpha0 as a value file (not a spectrum): added to every simulated beta as the
monopole beta_00 = sqrt(4 pi) alpha0, the same in every simulation.

    python delensalot/scripts/fiducial_spectra/make_alpha0.py --deg 0.3

writes delensalot/data/cls/secondaries/birefringence_alpha0_<deg>deg.dat (value file, see utility/fiducial_spectra.py).
"""
import argparse
from os.path import join as opj
import numpy as np

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--deg', type=float, required=True, help='isotropic rotation angle alpha0 in degrees')
    a = p.parse_args()
    from delensalot.utility import fiducial_spectra as spectra
    fn = opj(spectra.SPECTRA_DIR, 'secondaries', f'birefringence_alpha0_{a.deg:g}deg.dat')
    spectra.write_value(fn, 'birefringence', {'alpha0': np.deg2rad(a.deg)},
                        source=f'delensalot/scripts/fiducial_spectra/make_alpha0.py --deg {a.deg:g}',
                        model='isotropic rotation angle (fixed value, the same in every simulation; not a variance)', unit='rad',
                        usage='beta(n) = alpha0 + delta_beta(n): added to the simulated birefringence alm as beta_00 += sqrt(4 pi) alpha0 (healpy alm normalisation)')
    print('written', fn)