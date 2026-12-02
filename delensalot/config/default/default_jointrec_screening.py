"""Joint MAP reconstruction of lensing (phi) and screening (tau), full sky, T + P.

Same structure and bands as default_jointrec.py. Screening acts after lensing (X_dat = B exp(-tau) D_phi X + n),
component letter 'r' (plancklens modulation 'f' = -tau). Estimator key 'pr_tp': lensing gradient + screening, MV.
The fiducial C^{tau tau} is a screening add-on (scripts/fiducial_spectra/make_screening.py).
"""
import os
from os.path import join as opj
import numpy as np
import psutil

import delensalot
from delensalot import utils
from delensalot.utility.utils_hp import gauss_beam
from delensalot.config.config_helper import LEREPI_Constants as lc
from delensalot.config.metamodel import DEFAULT_NotAValue as DNaV, DEFAULT_NotASTR

# ---- band structure (as default_jointrec) ----
LMAX_SKY  = 5000
LMAX_DRAW = 6144
LMAX_SEC  = 6144
LMAX_GEOM = LMAX_DRAW+1024   # must be larger than LMAX_DRAW
GEOM_SIM  = ('thingauss', {'lmax': LMAX_GEOM, 'smax': 3})

DL_DEFAULT = {
    'job':{
        'jobs': ["generate_sim", "QE_lensrec", "MAP_lensrec"]
    },
    'data_source': {
        'gaussianized_sims': False,
        'flavour': 'pri',
        'libdir_suffix': 'generic',
        'geominfo': ('healpix', {'nside': 2048}),
        'fid_info': {
            'camb': 'FFP10_wdipole',
            'screening': {'rr': 'screening_lss_zmax3.dat'},
        },
        "CMB_info": {
            'space': 'cl',
            'libdir': DNaV,
            'fns': DNaV,
            'spin': 0,
            'lm_max': [LMAX_DRAW, LMAX_DRAW],
            'lm_max_sky': [LMAX_SKY, LMAX_SKY],
            'modifier': lambda x: x,
        },
        "sec_info": {
            'lensing': {
                'component': ['p'],
                'space': 'cl',
                'geominfo': GEOM_SIM,
                'LM_max': [LMAX_SEC, LMAX_SEC],
                'libdir': DNaV, 'fn': DNaV, 'scale': DNaV,
                'modifier': lambda x: x,
                'cl_modifier_factor': 1.0,
            },
            'screening': {
                'component': ['r'],
                'space': 'cl',
                'geominfo': GEOM_SIM,
                'LM_max': [LMAX_SKY, LMAX_SKY],
                'libdir': DNaV, 'fn': DNaV, 'scale': DNaV,
                'modifier': lambda x: x,
                'cl_modifier_factor': 1.0,
            },
        },
        "obs_info": {
            'noise_info': {
                'libdir': DNaV,
                'fns': DNaV,
                'nlev': {'P': 0.5, 'T': 0.5/np.sqrt(2)},
                'space': 'alm',
                'geominfo': ('healpix', {'nside': 2048}),
                'lm_max': [LMAX_SKY, LMAX_SKY],
            },
            'transfunction': gauss_beam(1.0/180/60 * np.pi, lmax=LMAX_SKY),
            'transfunction_label': 'gauss1.0',
        },
        "operator_info": {
            'lensing': {
                'epsilon': 1e-12,
                'Lmin': 2,
                'lm_max': [LMAX_DRAW, LMAX_DRAW],
                'LM_max': [LMAX_SEC, LMAX_SEC],
                'lm_max_obs': [LMAX_SKY, LMAX_SKY],
                'geominfo': GEOM_SIM,
                'perturbative': False,
            },
            'screening': {
                'Lmin': 1,
                'lm_max': [LMAX_DRAW, LMAX_DRAW],
                'LM_max': [LMAX_SKY, LMAX_SKY],
                'lm_max_obs': [LMAX_SKY, LMAX_SKY],
                'geominfo': GEOM_SIM,
                'perturbative': False,
            },
        },
        'fixed_secondary_seed': None,
        'operator_order': ['lensing', 'screening'],   # screening at the observed position, after lensing
    },
    'analysis': {
        'estimator_key': 'pr_tp',
        'idxs': np.arange(0,1),
        'TEMP_suffix': 'TP_FS_jointrec_screening',
        'Lmin': {'p': 2, 'w': 2, 'f': 1, 'r': 1},
        'LM_max': (4200, 4200),       # max reconstructed secondary
        'lm_max_pri': (4000, 4000),   # CMB
        'lm_max_sky': (4000, 4000),   # CMB
        'lmin_teb': (2, 2, 200),
        'idxs_mf': [],
        'mask_fn': None,
        'beam_FWHM': 1.0,
        'transfer_has_pixwindow': False,
        'secondary': {
            'lensing': {
                'geominfo': GEOM_SIM,
                'component': ['p', 'w'],
                'epsilon': 1e-12,
            },
            'screening': {
                'geominfo': GEOM_SIM,
                'component': ['r'],
            },
        },
        'operator_order': ['lensing', 'screening'],
    },
    'qerec':{
        'tasks': ['calc_fields'],
        'TP_strategy': 'separate',
        'cg_tol': 1e-7,
        "subtract_QE_meanfield": True,
    },
    'maprec': {
        'tasks': ['calc_fields'],
        'itmax': 1,
        'cg_tol': 1e-7,
        'mfvar': '',
        'soltn_cond': lambda it: True,
        "use_QE_starting_point": True,
        "use_QE_for_lowL": False,
    },
    'noisemodel': {
        'spatial_type': 'isotropic',
        'spectrum_type': 'white',
        'OBD': 'trunc',
        'nlev': {'P': .5, 'T': 0.5/np.sqrt(2)},
        'rhits_normalised': None,
        'geominfo': ('healpix', {'nside': 2048}),
        'nivt_map': None,
        'nivp_map': None,
    },
    'madel': {
        'data_from_CFS': False,
        'edges': lc.cmbs4_edges,
        'nlevels': [np.inf],
        'dlm_mod': False,
        'iterations': [5],
        'masks_fn': [],
        'lmax': 1024,
        'lmax_mask': lc.cmbs4_edges[-1],
        'Cl_fid': 'ffp10',
        'libdir_it': None,
        'binning': 'binned',
        'spectrum_calculator': "",
        'basemap': 'lens'
    },
    'phana': {
        'custom_WF_TEMP': None,
    },
    'computing': {
        'OMP_NUM_THREADS': np.max([0, int(psutil.cpu_count())-2])
    },
    'obd': {
        'libdir': DNaV,
        'rescale': 1,
        'tpl': 'template_dense',
        'nlev_dep': 1e4,
        'nside': 2048,
        'lmax': 200,
        'beam': 1.0,
    }
}
