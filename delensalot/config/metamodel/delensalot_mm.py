#!/usr/bin/env python

"""dlensalot_mm.py: Contains classes defining the metamodel of the Delensalot formalism.
    The metamodel is a structured representation, with the `DELENSALOT_Model` as the main building block.
    We use the attr package. It provides handy ways of validation (not currently used) and defaulting.
"""

import abc, attr, os, sys
from os.path import join as opj
from pathlib import Path
import numpy as np
import attr
import traceback

import logging
log = logging.getLogger(__name__)

from delensalot.config.metamodel import DEFAULT_NotAValue, DEFAULT_NotASTR
from delensalot.core import mpi
import importlib.util


class DELENSALOT_Concept:
    """An abstract element base type for the Dlensalot formalism."""
    __metaclass__ = abc.ABCMeta

    def __str__(self):
        """ overwrites __str__ to summarize dlensalot model in a prettier way

        Returns:
            str: A table with all attributes of the model
        """        
        _str = ''
        for key, val in self.__dict__.items():
            keylen = len(str(key))
            if type(val) in [list, np.ndarray, np.array, dict]:
                _str += '{}:'.format(key)+(20-keylen)*' '+'\t{}'.format(type(val))
            else:
                _str += '{}:'.format(key)+(20-keylen)*' '+'\t{}'.format(val)
            _str += '\n'
        return _str


@attr.s
class DELENSALOT_Job(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.
    delensalot can executte different jobs (QE reconstruction, simulation generation, MAP reconstruction, delensing, ..) which is controlled here.

    Attributes:
        jobs (list[str]): Job identifier(s)
    """
    jobs =                  attr.field(default=DEFAULT_NotAValue)


@attr.s
class DELENSALOT_Analysis(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.
    This class collects all configurations related to the specific analysis performed on the data.

    Attributes:
        key (str):                          reconstruction estimator key
        version (str):                      specific configuration for the esimator (e.g. `noMF`, which turns off mean-field subtraction)
        idxs (np.array[int]):            simulation indices to use for the delensalot job
        idxs_mf (np.array[int]):         simulation indices to use for the calculation of the mean-field
        TEMP_suffix (str):                  identifier to customize TEMP directory of the analysis
        Lrange (dict):                      reconstructed L range per component, {comp: (Lmin, Lmax)}, Lmax None = up to LM_max (e.g. 'f': (0, 0): alpha0 only). Must list every analysed component
        Lmin (int, list, dict):             legacy short form of Lrange: (Lmin, None) per component; ignored if Lrange is given
        zbounds (tuple[int or str,float]):  latitudinal boundary (-1 to 1), or identifier together with noise level ratio treshold at which lensing reconstruction is perfromed.
        zbounds_len (tuple[int]):           latitudinal extended boundary at which lensing reconstruction is performed, and used for iterative lensing reconstruction
        lm_max_ivf (tuple[int]):            maximum `\ell` and m for which inverse variance filtering is done
        lm_max_blt (tuple[int]):            maximum `\ell` and m for which B-lensing template is calculated
        mask (list[str]):                   TBD
        lmin_teb (int):                     minimum `\ell` and m of the data which the reconstruction uses, and is set to zero below via the transfer function
        fid_info (dict):                    fiducial spectra the reconstruction assumes, same form as DELENSALOT_DataSource.fid_info; None = the sim truth (data_source.fid_info)
        alpha0_prior (dict):                prior on the isotropic birefringence angle (only used if Lmin['f'] = 0): {'type': 'flat'} (default) or {'type': 'gaussian', 'mean_deg': .., 'sigma_deg': ..}
        cpp (str):                          path to the power spectrum of the prior for the iterative reconstruction
        beam (float):                       The beam used in the filters
    """
    LM_max =                attr.field(default=DEFAULT_NotAValue)
    lm_max_pri =            attr.field(default=DEFAULT_NotAValue)
    lm_max_sky =            attr.field(default=DEFAULT_NotAValue)
    estimator_key =         attr.field(default=DEFAULT_NotAValue)
    idxs =                  attr.field(default=DEFAULT_NotAValue)
    idxs_mf =               attr.field(default=DEFAULT_NotAValue)
    TEMP_suffix =           attr.field(default=DEFAULT_NotAValue)
    mask_fn =               attr.field(default=DEFAULT_NotAValue)
    Lmin =                  attr.field(default=DEFAULT_NotAValue)
    Lrange =                attr.field(default=DEFAULT_NotAValue)
    lmin_teb =              attr.field(default=DEFAULT_NotAValue)
    fid_info =              attr.field(default=None)
    alpha0_prior =          attr.field(default=None)
    beam_FWHM =             attr.field(default=DEFAULT_NotAValue)
    transfer_has_pixwindow =attr.field(default=DEFAULT_NotAValue)
    CLfids =                attr.field(default=DEFAULT_NotAValue)
    secondary =             attr.field(default=DEFAULT_NotAValue)
    operator_order =        attr.field(default=DEFAULT_NotAValue)
    


@attr.s
class DELENSALOT_DataSource(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.
    This class collects all configurations related to the input maps, and values can differ from the noise model and analysis.

    Attributes:
        flavour (str):      can be 'pri' (prior, unlensed CMB), 'sec' (secondary, lensed CMB), 'obs' (observed, lensed CMB + noise)
        libdir_suffix (str):  custom suffix to be added where the maps are located
        generator_key (str):   key to identify the type of map generation. Can be 'pwf' (lensed CMB + noise), 'p' (lensed CMB only), 'f' (birefringence field)
        geominfo:      the geometric information of the maps, lenspyx style
        fid_info:      the fiducial power spectra used for generating the maps
        CMB_info:      the CMB power spectra used for generating the maps
        sec_info:      the secondary (lensing, birefringence) information used for generating the maps
        obs_info:      the observation information used for generating the maps (noise levels, beam, transfer function)
        operator_info: the operators used for generating the maps (lensing, birefringence)

    """
    gaussianized_sims =     attr.field(default=DEFAULT_NotAValue)
    flavour =               attr.field(default=DEFAULT_NotAValue)
    libdir_suffix =         attr.field(default='generic')
    geominfo =              attr.field(default=DEFAULT_NotAValue)
    fid_info =              attr.field(default=DEFAULT_NotAValue)
    CMB_info =              attr.field(default=DEFAULT_NotAValue)
    sec_info =              attr.field(default=DEFAULT_NotAValue)
    obs_info =              attr.field(default=DEFAULT_NotAValue)
    operator_info =         attr.field(default=DEFAULT_NotAValue)
    fixed_secondary_seed =  attr.field(default=DEFAULT_NotAValue)
    operator_order =        attr.field(default=DEFAULT_NotAValue)


@attr.s
class DELENSALOT_Noisemodel(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.
    This class collects all configurations related to the noise model used for Wiener-filtering the data.

    Attributes:
        spectrum_type (str):    TBD
        OBD (str):              OBD identifier. Can be 'OBD', 'trunc'. Defines how lowest B-modes will be handled.
        nlev (dict):         (central) noise level of temperature and polarization data in muK arcmin.
        rhits_normalised (str): path to the hits-count map, used to calculate the noise levels, and the mask tracing the noise level. Second entry in tuple is the <inverse hits-count multiplier>.
        geominfo (tuple): geominfo of the noise map
    """
    spectrum_type =         attr.field(default=DEFAULT_NotAValue)
    OBD =                   attr.field(default=DEFAULT_NotAValue)
    nlev =                  attr.field(default=DEFAULT_NotAValue)
    geominfo =              attr.field(default=DEFAULT_NotAValue)
    rhits_normalised =      attr.field(default=DEFAULT_NotAValue)
    nivt_map =              attr.field(default=DEFAULT_NotAValue)
    nivp_map =              attr.field(default=DEFAULT_NotAValue)


@attr.s
class DELENSALOT_QErec(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.
    This class collects all configurations related to the quadratic estimator reconstruction job.

    Attributes:
        tasks (list[tuple]):        tasks to perfrom. Can be any combination of :code:`calc_phi`, :code:`calc_meanfield`, :code:`calc_blt`
        filtering_type (str):       can be either 'isotropic' (unmasked sky) or 'anisotropic' (masked sky)
        TP_strategy (str):          Can be 'separate' or 'joint', defines if T and P quadratic estimators are filtered separately or jointly
        cg_tol (float):             tolerance of the conjugate gradient method
        lm_max_qlm (type):          maximum multipole `\ell` and m to reconstruct the lensing potential
        cl_analysis (bool):         If tru, performs lensing power spectrum analysis
        blt_pert (bool):            If True, delensing is performed perurbitivly (recommended)
        derotate (bool or tuple): True or (lmin, lmax): QE on the data derotated by the pseudo-EB angle (own QE folder); alpha-hat is added back as beta_00
    
    """
    tasks =                 attr.field(default=DEFAULT_NotAValue)
    filtering_type =        attr.field(default=DEFAULT_NotAValue)
    estimator_key =         attr.field(default=None)
    TP_strategy =           attr.field(default=DEFAULT_NotAValue)
    qlm_type =              attr.field(default=DEFAULT_NotAValue)
    cg_tol =                attr.field(default=DEFAULT_NotAValue)
    subtract_QE_meanfield = attr.field(default=DEFAULT_NotAValue)
    qmflm_fns =             attr.field(default=None)
    derotate =              attr.field(default=DEFAULT_NotAValue)


@attr.s
class DELENSALOT_MAPrec(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.
    This class collects all configurations related to the iterative reconstruction job.

    Attributes:
        tasks (list[str]):          tasks to perfrom. Can be any combination of :code:`calc_phi`, :code:`calc_meanfield`, :code:`calc_blt`
        itmax (int):                maximum number of iterations
        cg_tol (float):             tolerance of the conjugate gradient method
        iterator_typ (str):         mean-field handling identifier. Can be either 'const_mf' or 'pert_mf'
        filtering_type (str):       can be either 'isotropic' (unmasked sky) or 'anisotropic' (masked sky)
        lenjob_geominfo (str):      can be 'healpix_geominfo', 'thin_gauss' or 'pbdGeometry'
        lenjob_pbgeominfo (str):    can be 'healpix_geominfo', 'thin_gauss' or 'pbdGeometry'
        lm_max_unl (tuple[int]):    maximum multipoles `\ell` and m for reconstruction the unlensed CMB
        lm_max_qlm (tuple[int]):    maximum multipoles L and m for reconstruction the lensing potential
        qmflm_fns (dict):           paths to precalculated mean-fields. Must be a qlm, i.e. unnormalized
        soltn_cond (type):          TBD
        stepper (DELENSALOT_STEPPER):configuration for updating the current likelihood iteration point with the likelihood gradient
              
    """
    tasks =                 attr.field(default=DEFAULT_NotAValue)
    itmax =                 attr.field(default=DEFAULT_NotAValue)
    filtering_type =        attr.field(default=DEFAULT_NotAValue)
    cg_tol =                attr.field(default=DEFAULT_NotAValue)
    soltn_cond =            attr.field(default=DEFAULT_NotAValue)
    gradient_descs =        attr.field(default=DEFAULT_NotAValue)
    filter_desc =           attr.field(default=DEFAULT_NotAValue)
    curvature_desc =        attr.field(default=DEFAULT_NotAValue)
    desc =                  attr.field(default=DEFAULT_NotAValue)
    use_QE_for_lowL =       attr.field(default=DEFAULT_NotAValue)
    use_QE_starting_point = attr.field(default=DEFAULT_NotAValue)

    
@attr.s
class DELENSALOT_Mapdelensing(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.
    This class collects all configurations related to the internal map delensing job.

    Attributes:
        data_from_CFS (bool):   if set, use B-lensing templates located at the $CFS directory instead of the $TEMP directory\n
        edges (np.array):       binning to calculate the (delensed) power spectrum on\n
        iterations (list[int]): which iterations to calculate delensed power spectrum for\n
        nlevels (list[float]):  noiselevel ratio treshold up to which the maps are delensed, uses the rhits_normalized map to generate masks.
        lmax (int):             maximum multipole to calculate the (delensed) power spectrum\n
        Cl_fid (type):          fiducial power spectrum, and needed for template calculation of the binned power spectrum package\n
        libdir_it (type):       TBD\n
        binning (type):         can be either 'binned' or 'unbinned'. If 'unbinned', overwrites :code:`edges` and calculates power spectrum for each multipole\n
        spectrum_calculator (package): name of the package of the power spectrum calculator. Can be 'healpy' if :code:`binning=unbinned`\n
        masks_fn (list[str]):   the sky patches to calculate the power spectra on. Note that this is different to using `nlevels`. Here, no tresholds are calculated, but masks are used 'as is' for delensing.\n
        basemap (str):          the delensed map Bdel is calculated as Bdel = basemap - blt. Basemap can be two things: 'obs' or 'lens', where 'obs' will use the observed sky map, and lens will use the pure B-lensing map.
    """

    data_from_CFS =         attr.field(default=DEFAULT_NotAValue)
    edges =                 attr.field(default=DEFAULT_NotAValue)
    iterations =            attr.field(default=DEFAULT_NotAValue)
    nlevels =               attr.field(default=DEFAULT_NotAValue)
    lmax =                  attr.field(default=DEFAULT_NotAValue)
    Cl_fid =                attr.field(default=DEFAULT_NotAValue)
    libdir_it =             attr.field(default=DEFAULT_NotAValue)
    binning =               attr.field(default=DEFAULT_NotAValue)
    spectrum_calculator =   attr.field(default=DEFAULT_NotAValue)
    masks_fn =              attr.field(default=DEFAULT_NotAValue)
    basemap =               attr.field(default=DEFAULT_NotAValue)

@attr.s
class DELENSALOT_Phianalysis(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.
    This class collects all configurations related to the internal map delensing job.

    Attributes:
        custom_WF_TEMP (str):   Path to the dir of an exisiting WF. fn must be 'WFemp_%s_simall%s_itall%s_avg.npy'\n
    """
    custom_WF_TEMP =        attr.field(default=DEFAULT_NotAValue)


@attr.s
class DELENSALOT_OBD(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.
    This class collects all configurations related to the overlapping B-mode deprojection.

    Attributes:
        libdir (str):       path to the OBD matrix
        rescale (float):    rescaling of OBD matrix amplitude. Useful if matrix already calculated, but noiselevel changed
        tpl (type):         function name for calculating OBD matrix
        nlev_dep (float):   deprojection factor, or, strength of B-mode deprojection                   
    """
    libdir =                attr.field(default=DEFAULT_NotAValue)
    rescale =               attr.field(default=DEFAULT_NotAValue)
    tpl =                   attr.field(default=DEFAULT_NotAValue)
    nlev_dep =              attr.field(default=DEFAULT_NotAValue)


@attr.s
class DELENSALOT_Computing(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.
    This class collects all configurations related to the usage of computing resources.

    Attributes:
        OMP_NUM_THREADS (int):  number of threads used per Job
    """
    OMP_NUM_THREADS =       attr.field(default=DEFAULT_NotAValue)


@attr.s
class DELENSALOT_Model(DELENSALOT_Concept):
    """A root model element type of the Dlensalot formalism.

    Attributes:
        defaults_to (str):              Identifier for default-dictionary if user hasn't specified value in configuration file
        job (DELENSALOT_Job):            delensalot can executte different jobs (QE reconstruction, simulation generation, MAP reconstruction, delensing, analyse_phi) which is controlled here
        analysis (DELENSALOT_Analysis):  configurations related to the specific analysis performed on the data
        data (DELENSALOT_Data):          configurations related to the input CMB maps
        noisemodel (DELENSALOT_Noisemodel):  configurations related to the noise model used for Wiener-filtering the data
        qerec (DELENSALOT_Qerec):        configurations related to the quadratic estimator reconstruction job
        itrec (DELENSALOT_Itrec):        configurations related to the iterative reconstruction job
        madel (DELENSALOT_Mapdelensing): configurations related to the internal map delensing job
        config (DELENSALOT_Config):      configurations related to general behaviour to the operating system
        computing (DELENSALOT_Computing):    configurations related to the usage of computing resources
        obd (DELENSALOT_OBD):            configurations related to the overlapping B-mode deprojection
        phana (DELENSALOT_Phyanalysis):  configurations related to the simple power spectrum analaysis of phi

    """
    
    defaults_to =           attr.field(default='default_jointrec')
    validate_model =        attr.field(default=True)
    job =                   attr.field(default=DELENSALOT_Job())
    analysis =              attr.field(default=DELENSALOT_Analysis())
    data_source =           attr.field(default=DELENSALOT_DataSource())
    noisemodel =            attr.field(default=DELENSALOT_Noisemodel())
    qerec =                 attr.field(default=DELENSALOT_QErec())
    maprec =                attr.field(default=DELENSALOT_MAPrec())
    madel =                 attr.field(default=DELENSALOT_Mapdelensing())
    computing =             attr.field(default=DELENSALOT_Computing())
    obd =                   attr.field(default=DELENSALOT_OBD())
    phana =                 attr.field(default=DELENSALOT_Phianalysis())
    

    def __attrs_post_init__(self):
        """Ensure missing attributes are set to their class-level default values."""
        for field in attr.fields(self.__class__):
            if not hasattr(self, field.name) or getattr(self, field.name) is None:
                setattr(self, field.name, field.default)

        if mpi.rank==0: print('setting defaults')
        default_path = Path(__file__).parent.parent / f"default/{self.defaults_to.replace('.py', '')}.py"
        spec = importlib.util.spec_from_file_location("default", default_path)
        default_module = importlib.util.module_from_spec(spec)
        sys.modules["default"] = default_module
        spec.loader.exec_module(default_module)
        default_dict = default_module.DL_DEFAULT

        def update_defaults(target, defaults):
            """Recursively update target with default values, ensuring all keys from defaults exist."""
            for key, default_value in defaults.items():
                if isinstance(target, dict):
                    if key not in target or np.all(target[key] == DEFAULT_NotAValue):
                        target[key] = default_value
                    elif isinstance(default_value, dict) and isinstance(target[key], dict):
                        update_defaults(target[key], default_value)
                else:  # Handle object attributes
                    if not hasattr(target, key) or np.all(getattr(target, key) == DEFAULT_NotAValue):
                        setattr(target, key, default_value)
                    elif isinstance(default_value, dict) and isinstance(getattr(target, key), dict):
                        update_defaults(getattr(target, key), default_value)

        # apply updates to all top-level attributes
        for default_key, default_value in default_dict.items():
            if default_key in ['defaults_to', 'validate_model']:
                continue  # Skip special attributes
            if default_key in ['data_source']:#, 'analysis']:
                # NOTE this only updates secondary keys if any secondary is actually listed in the analysis of the config file. 
                # By this I make sure that the library only receives the secondaries that the user wants,
                # while at the same time setting the defaults for that secondary if the user did not specify
                for value in default_dict[default_key]:
                    target_attr = getattr(self, default_key)
                    if value in ['sec_info']: #, 'secondary']:
                        attr_value = getattr(target_attr, value)
                        if attr_value == DEFAULT_NotAValue:
                            # NOTE if no sec_info is given, we need to set the default sec_info
                            setattr(target_attr, value, default_value[value])
                        else:
                            for sub_key in default_value[value]:
                                if sub_key in getattr(target_attr, value, {}):
                                    update_defaults(getattr(target_attr, value)[sub_key], default_value[value][sub_key])
                    else:
                        attr_value = getattr(target_attr, value)
                        if isinstance(attr_value, dict):
                            update_defaults(attr_value, default_value[value])
                        else:
                            if attr_value == DEFAULT_NotAValue:
                                setattr(target_attr, value, default_value[value])
                            else:
                                setattr(target_attr, value, attr_value)
            else:
                if not hasattr(self, default_key) or getattr(self, default_key) == DEFAULT_NotAValue:
                    setattr(self, default_key, default_value)
                update_defaults(getattr(self, default_key), default_value)

    def fill_with_defaults(self):
        self.__attrs_post_init__()
