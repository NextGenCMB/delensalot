"""Lensing-only MAP reconstruction from polarization, full sky, homogeneous white noise.

Used by 01_lensing_fullsky.ipynb. Everything not set here comes from delensalot/config/default/default_jointrec.py.

Bands: the data (lm_max_sky) and the delensed CMB solved for (lm_max_pri) share one band, LBAND. That is fine
only because at this noise level the noise dominates E and B near the band edge. With much lower noise
(e.g. 1 muK-arcmin at LBAND = 3000) a hard edge in the solved-for CMB biases the lowest lensing multipoles low;
then lm_max_pri has to exceed lm_max_sky (about +1000).
"""
import numpy as np
from delensalot.config.metamodel.delensalot_mm import *
from delensalot.utility.utils_hp import gauss_beam

NLEV_P = 3.0     # polarization noise level in muK-arcmin (temperature: NLEV_P / sqrt(2))
BEAM   = 1.4     # Gaussian beam FWHM in arcmin
LBAND  = 3000    # CMB multipoles used from the data = delensed CMB solved for = lensing multipoles reconstructed
LDRAW  = LBAND + 1000                                    # simulations: unlensed CMB and lensing drawn up to here,
GEOM_SIM = ('thingauss', {'lmax': LDRAW + 1000, 'smax': 3})   # so that lensing feeds power into the band from above
NSIDE  = 2048    # resolution of the noise maps (HEALPix is accurate up to l ~ 2 nside)

delensalot_model = DELENSALOT_Model(
    defaults_to = 'default_jointrec',
    job = DELENSALOT_Job(jobs = ["generate_sim", "QE_lensrec", "MAP_lensrec"]),
    analysis = DELENSALOT_Analysis(
        TEMP_suffix = f'first_steps_lensing_fullsky_n{NLEV_P:g}_b{BEAM:g}_l{LBAND}',   # results go to $SCRATCH/delensalot_analysis/<TEMP_suffix>...
        estimator_key = 'p_p',                          # reconstruct the lensing gradient 'p' from polarization data '_p'
        idxs = np.arange(1),                            # simulation indices to reconstruct
        idxs_mf = np.array([]),                         # no mean-field simulations (full sky, homogeneous noise)
        beam_FWHM = BEAM,
        lm_max_sky = (LBAND, LBAND),                    # CMB multipoles used from the data
        lm_max_pri = (LBAND, LBAND),                    # delensed (unlensed) CMB solved for
        LM_max = (LBAND, LBAND),                        # lensing multipoles reconstructed
        Lmin = {'p': 2},
        lmin_teb = (30, 30, 200),                        # data multipoles below these are not used (T, E, B)
        transfer_has_pixwindow = False,
        operator_order = ['lensing'],
    ),
    data_source = DELENSALOT_DataSource(
        flavour = 'pri',                                # simulate from power spectra: unlensed CMB -> lensed -> observed
        libdir_suffix = f'first_steps_n{NLEV_P:g}_b{BEAM:g}_l{LBAND}',   # own folder for the simulations (other bands/noise don't collide)
        CMB_info = {'lm_max': (LDRAW, LDRAW), 'lm_max_sky': (LBAND, LBAND)},
        sec_info = {'lensing': {'component': ['p'], 'LM_max': (LDRAW, LDRAW), 'geominfo': GEOM_SIM}},
        obs_info = {'noise_info': {'nlev': {'P': NLEV_P, 'T': NLEV_P / np.sqrt(2)}, 'lm_max': (LBAND, LBAND),
                                   'geominfo': ('healpix', {'nside': NSIDE})},
                    'transfunction': gauss_beam(BEAM / 180 / 60 * np.pi, lmax=LBAND),
                    'transfunction_label': f'gauss{BEAM:g}'},
        operator_info = {'lensing': {'lm_max': (LDRAW, LDRAW), 'LM_max': (LDRAW, LDRAW), 'lm_max_obs': (LBAND, LBAND),
                                     'geominfo': GEOM_SIM}},
        operator_order = ['lensing'],
    ),
    noisemodel = DELENSALOT_Noisemodel(                 # noise model of the filter (here matching the simulated noise)
        nlev = {'P': NLEV_P, 'T': NLEV_P / np.sqrt(2)},
        geominfo = ('healpix', {'nside': NSIDE}),
    ),
    qerec = DELENSALOT_QErec(tasks = ["calc_fields"], filtering_type = 'isotropic', cg_tol = 1e-6, subtract_QE_meanfield = False),
    maprec = DELENSALOT_MAPrec(tasks = ["calc_fields"], filtering_type = 'anisotropic', itmax = 3, cg_tol = 1e-5,
                               use_QE_for_lowL = False, use_QE_starting_point = True),
)
