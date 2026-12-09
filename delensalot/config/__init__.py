"""config.__init__.py: The config module handles the communication to the user, the configuration files, and the mapping between a configuration file to a valid delensalot model
"""

safelist = [
    'version',
    'estimator_key',
    'generator_key',
    'jobs',
    'idxs',
    'idxs_mf',
    'tasks',
    'iterations',
    'cl_analysis',
    'blt_pert',
    'itmax',
    'cg_tol',
    'mfvar',
    'dlm_mod',
    'spectrum_calculator',
    'binning',
    'outdir_plot_root',
    'outdir_plot_rel',
    'OMP_NUM_THREADS',
    'rhits_normalised',
    'masks_fn',
    'secondaries',
    'libdir_suffix',
    'mfvar', #not really safe, but ok for now as long as you know what you do
    'operator_info',
    "subtract_QE_meanfield",
    "Lmin", # safe if MAP folder deleted
    "Lrange", # safe if MAP folder deleted
]

DEFAULT_NotAValue = -123456789