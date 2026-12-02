"""Screening (optical depth) spectrum C_L^{tau tau} as a delensalot add-on, column RR.

    python scripts/fiducial_spectra/make_screening.py --model lss --lmax 7000
    python scripts/fiducial_spectra/make_screening.py --model white --A 1e-9 --lmax 7000
    python scripts/fiducial_spectra/make_screening.py --model lss --scale 1000 --lmax 7000   # boosted, for tests

writes delensalot/data/cls/secondaries/screening_<model>_<params>[_x<scale>].dat (add-on convention, see utility/fiducial_spectra.py).
--scale multiplies the spectrum (e.g. a detectable tau for tests); it goes into the file name and header.

Models
  lss    late-time screening by ionized gas (Limber):
             C_L = int dchi W_tau(chi)^2 / chi^2  S_e(k)^2 P_NL(k, z),   k = (L + 1/2) / chi,
         W_tau = sigma_T n_e0 (1+z)^2 (H and He fully ionized), z < zmax, CAMB halofit P_NL with the FFP10 parameters,
         S_e(k) = gas-to-matter profile ratio of a halo of mass M (NFW gas with concentration c_gas, a fraction f_ej
         ejected to eta virial radii). Same model as the CMB x LSS forecast (phi_tau_forecast.py, sec. 6); it is a toy
         two-halo-like model and sets only the order of magnitude of the prior.
  white  C_L = A for L >= Lmin: a broad, featureless prior (e.g. for the hardening limit of the joint estimate).

L = 0 (the mean optical depth) is degenerate with A_s and never part of this spectrum.
"""
import argparse
from os.path import join as opj
import numpy as np

# FFP10 cosmology (as in FFP10_wdipole_params.ini / the CMB x LSS forecast)
FFP10 = dict(H0=67.01904, ombh2=0.02216571, omch2=0.1202944, mnu=0.06, num_massive_neutrinos=1, nnu=3.046,
             omk=0., tau=0.06018107, ns=0.9636852, As=2.119631e-9, YHe=0.2453006)
GAS = dict(M=2e13, c=5., c_gas=3., f_ej=0.3, eta=3.)      # M in Msun/h
SIGT, MP, MPC = 6.6524587e-29, 1.67262192e-27, 3.0856776e22  # m^2, kg, m


def _u_nfw(k, M, c, rho_m0):
    """Fourier transform of a truncated NFW profile (normalized to 1 at k = 0), and its virial radius R200m [Mpc]."""
    from scipy.special import sici
    R = (3 * M / (4 * np.pi * 200 * rho_m0)) ** (1 / 3.)
    x = np.maximum(np.atleast_1d(k) * R / c, 1e-8)
    si1, ci1 = sici((1 + c) * x)
    si0, ci0 = sici(x)
    u = (np.sin(x) * (si1 - si0) - np.sin(c * x) / ((1 + c) * x) + np.cos(x) * (ci1 - ci0)) / (np.log(1 + c) - c / (1 + c))
    return u, R


def screening_lss(lmax, Lmin=1, zmax=3., gas=GAS, nz=400):
    import camb
    h = FFP10['H0'] / 100.
    pars = camb.set_params(**FFP10, halofit_version='takahashi')
    res = camb.get_results(pars)
    zs = np.concatenate([[0.], np.geomspace(1e-3, zmax, 150)])
    PK = camb.get_matter_power_interpolator(pars, nonlinear=True, hubble_units=False, k_hunit=False, kmax=60., zs=zs)

    om = (FFP10['ombh2'] + FFP10['omch2'] + FFP10['mnu'] / 93.14) / h ** 2
    rho_m0 = om * 2.775e11 * h ** 2                                              # Msun / Mpc^3
    rho_b0 = FFP10['ombh2'] * 1.87847e-26                                        # kg / m^3
    sigt_ne0 = SIGT * (1 - FFP10['YHe'] / 2) * rho_b0 / MP * MPC                 # 1 / Mpc

    def S_e(k):
        um, R = _u_nfw(k, gas['M'] / h, gas['c'], rho_m0)
        ug, _ = _u_nfw(k, gas['M'] / h, gas['c_gas'], rho_m0)
        ue = (1 - gas['f_ej']) * ug + gas['f_ej'] * np.exp(-0.5 * (k * gas['eta'] * R) ** 2)
        return np.clip(ue / np.maximum(um, 1e-3), 0., 2.)

    z = np.linspace(5e-3, zmax, nz)
    chi = res.comoving_radial_distance(z)
    dchi = np.gradient(chi)
    W = sigt_ne0 * (1 + z) ** 2
    cl = np.zeros(lmax + 1)
    for L in range(Lmin, lmax + 1):
        k = (L + 0.5) / chi
        cl[L] = np.sum(W ** 2 / chi ** 2 * S_e(k).ravel() ** 2 * PK.P(z, k, grid=False) * dchi)
    return cl


def screening_white(A, lmax, Lmin=1):
    cl = np.zeros(lmax + 1)
    cl[Lmin:] = A
    return cl


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['lss', 'white'], default='lss')
    p.add_argument('--lmax', type=int, default=7000)
    p.add_argument('--Lmin', type=int, default=1)
    p.add_argument('--zmax', type=float, default=3., help='lss: upper redshift of the ionized-gas kernel')
    p.add_argument('--A', type=float, default=1e-9, help='white: C_L amplitude')
    p.add_argument('--scale', type=float, default=1., help='multiply the spectrum, e.g. for tests with a detectable tau')
    a = p.parse_args()
    from delensalot.utility import fiducial_spectra as spectra
    cmd = f'delensalot/scripts/fiducial_spectra/make_screening.py --model {a.model} --lmax {a.lmax} --Lmin {a.Lmin}'
    if a.model == 'lss':
        cl = screening_lss(a.lmax, a.Lmin, a.zmax)
        fn = opj(spectra.SPECTRA_DIR, 'secondaries', f'screening_lss_zmax{a.zmax:g}.dat')
        meta = dict(model=f"late-time ionized gas, Limber, CAMB halofit (FFP10), toy S_e(k): M = {GAS['M']:g} Msun/h, "
                          f"c = {GAS['c']:g}, c_gas = {GAS['c_gas']:g}, f_ej = {GAS['f_ej']:g}, eta = {GAS['eta']:g}, z < {a.zmax:g}")
        cmd += f' --zmax {a.zmax:g}'
    else:
        cl = screening_white(a.A, a.lmax, a.Lmin)
        fn = opj(spectra.SPECTRA_DIR, 'secondaries', f'screening_white_A{a.A:g}.dat')
        meta = dict(model=f'white, C_L = {a.A:g}')
        cmd += f' --A {a.A:g}'
    if a.scale != 1.:
        cl = cl * a.scale
        fn = fn.replace('.dat', f'_x{a.scale:g}.dat')
        meta['scale'] = f'{a.scale:g} (spectrum multiplied, for tests)'
        cmd += f' --scale {a.scale:g}'
    spectra.write_addon(fn, 'screening', {'rr': cl}, source=cmd, Lmin=a.Lmin, **meta)
    print('written', fn)
