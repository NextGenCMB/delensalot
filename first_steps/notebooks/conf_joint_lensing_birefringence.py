"""Joint MAP reconstruction of lensing (gradient and curl) and anisotropic birefringence, full sky, from polarization.

Used by 03_joint_lensing_birefringence.ipynb. Everything not set here comes from delensalot/config/default/default_jointrec.py,
including the fiducial spectra: FFP10 for the CMB and lensing gradient, post-Born curl, scale-invariant birefringence (A_CB = 1e-7).

One band for data and delensed CMB (lm_max_sky = lm_max_pri) is fine only if the noise dominates E and B near the band
edge; otherwise the lowest lensing multipoles are biased low. Here: 1 muK-arcmin with a 7 arcmin beam at LBAND = 3000.
"""
import numpy as np
from delensalot.config.metamodel.delensalot_mm import *
from delensalot.utility.utils_hp import gauss_beam

NLEV_P = 1.0     # polarization noise level in muK-arcmin (temperature: NLEV_P / sqrt(2))
BEAM   = 7.0     # Gaussian beam FWHM in arcmin: very deep but low resolution, so the noise dominates E at the band edge
                 # (E Wiener weight 0.01 at l = 3000) while lensing B-modes are well measured up to l ~ 1000
LBAND  = 3000    # CMB multipoles used from the data = delensed CMB solved for = secondary multipoles reconstructed
LDRAW  = LBAND + 1000                                    # simulations: unlensed CMB and lensing drawn up to here
GEOM_SIM = ('thingauss', {'lmax': LDRAW + 1000, 'smax': 3})
NSIDE  = 2048    # resolution of the noise maps
OPERATOR_ORDER = ['birefringence', 'lensing']  # data model, applied left to right: rotate by beta first, then lens

delensalot_model = DELENSALOT_Model(
    defaults_to = 'default_jointrec',
    job = DELENSALOT_Job(jobs = ["generate_sim", "QE_lensrec", "MAP_lensrec"]),
    analysis = DELENSALOT_Analysis(
        TEMP_suffix = f'first_steps_joint_lensing_birefringence_n{NLEV_P:g}_b{BEAM:g}_l{LBAND}',
        estimator_key = 'pwf_p',                        # lensing gradient 'p', curl 'w', birefringence 'f' from polarization '_p'
        idxs = np.arange(1),
        idxs_mf = np.array([]),
        beam_FWHM = BEAM,
        lm_max_sky = (LBAND, LBAND),
        lm_max_pri = (LBAND, LBAND),
        LM_max = (LBAND, LBAND),
        Lmin = {'p': 2, 'w': 2, 'f': 2},
        lmin_teb = (30, 30, 30),
        transfer_has_pixwindow = False,
        operator_order = OPERATOR_ORDER,
    ),
    data_source = DELENSALOT_DataSource(
        flavour = 'pri',
        libdir_suffix = f'first_steps_joint_n{NLEV_P:g}_b{BEAM:g}_l{LBAND}',
        CMB_info = {'lm_max': (LDRAW, LDRAW), 'lm_max_sky': (LBAND, LBAND)},
        sec_info = {'lensing': {'component': ['p', 'w'], 'LM_max': (LDRAW, LDRAW), 'geominfo': GEOM_SIM},
                    'birefringence': {'component': ['f'], 'LM_max': (LBAND, LBAND), 'geominfo': GEOM_SIM}},
        obs_info = {'noise_info': {'nlev': {'P': NLEV_P, 'T': NLEV_P / np.sqrt(2)}, 'lm_max': (LBAND, LBAND),
                                   'geominfo': ('healpix', {'nside': NSIDE})},
                    'transfunction': gauss_beam(BEAM / 180 / 60 * np.pi, lmax=LBAND),
                    'transfunction_label': f'gauss{BEAM:g}'},
        operator_info = {'lensing': {'lm_max': (LDRAW, LDRAW), 'LM_max': (LDRAW, LDRAW), 'lm_max_obs': (LBAND, LBAND),
                                     'geominfo': GEOM_SIM},
                         'birefringence': {'lm_max': (LDRAW, LDRAW), 'LM_max': (LBAND, LBAND), 'lm_max_obs': (LBAND, LBAND),
                                           'geominfo': GEOM_SIM}},
        operator_order = OPERATOR_ORDER,
    ),
    noisemodel = DELENSALOT_Noisemodel(
        nlev = {'P': NLEV_P, 'T': NLEV_P / np.sqrt(2)},
        geominfo = ('healpix', {'nside': NSIDE}),
    ),
    qerec = DELENSALOT_QErec(tasks = ["calc_fields"], filtering_type = 'isotropic', cg_tol = 1e-6, subtract_QE_meanfield = False),
    maprec = DELENSALOT_MAPrec(tasks = ["calc_fields"], filtering_type = 'anisotropic', itmax = 3, cg_tol = 1e-5,
                               use_QE_for_lowL = False, use_QE_starting_point = True),
)
