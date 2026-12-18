import numpy as np
from os.path import join as opj
import os
import healpy as hp
from importlib.machinery import SourceFileLoader

from scipy.interpolate import UnivariateSpline as spline

from plancklens.sims import planck2018_sims
from plancklens.utils import mchash, cls_dot, stats
from plancklens import qresp, nhl
from plancklens.n1 import n1 as n1_lib

from delensalot import utils
from delensalot.utils import cli
from delensalot.biases.iterative_biases import IterativeBiases, compute_hash
from delensalot.biases.rdn0_lib import MapRdn0, QeRdn0, effective_response
from delensalot.core import cachers
from delensalot.core.iterator import statics
from delensalot.utility import utils_hp as uhp
from delensalot.utility.utils_hp import alm_copy
from delensalot.utility.utils_plot import bnd
import delensalot.core.mpi as mpi

from lensitbiases import n1_fft


class cpp_sims_lib:
    def __init__(
            self, k:str,  param_file:str, tol:int, eps:int,  version:str='', 
            qe_version='', label:str='', n0n1_libdir:str or None=None, cache_in_home=False, verbose=False,
            use_grad_cls=True, **kwargs):
        """Helper library to plot results from MAP estimation of simulations.

        For new code, see delensalot.utility.map_cls (MapPlms, MapCls), which loads the MAP
        estimates and their spectra without depending on the parameter file layout.

        This class loads the results of the runs done with the param_file and the options asked
        You should first make sure you have run the iterations on the simulations you want to load.

        Args:
            n0n1_libdir:N0 and N1, for QE and MAP will be loaded or stored there
            cache_in_home: The default cacher is on the scratch but can cache things in the home if True
            use_grad_cls: computes the responses of the QE and of the MAP, which normalise the estimates and
                their N0 and N1, with the gradient-lensed CMB spectra (as plancklens does for the QE) rather
                than the lensed ones. The resp_gradcls and use_grad_cls arguments of the methods default to it.
        """
        self.k = k
        self.version = version
        self.qe_version = qe_version
        self.verbose = verbose
        self.use_grad_cls = use_grad_cls
        self.tol = tol 
        self.eps = eps
        self.label = label
        # Load the parameters defined in the param_file
        self.param_file = param_file
        try:
            self.param = SourceFileLoader(param_file, param_file +'.py').load_module()
        except FileNotFoundError:
            self.param = SourceFileLoader(param_file, param_file).load_module()
        if verbose:
            print('Loaded param file ' + param_file)

        self.TEMP =  self.param.TEMP
        self.lmax_qlm = self.param.lmax_qlm
        self.mmax_qlm = self.param.mmax_qlm
        self.cache_in_home = cache_in_home

        if self.cache_in_home is False:
            self.cachedir = self.TEMP
        else:
            splt = self.TEMP.split('/')[-2:]
            self.cachedir = opj(os.environ['HOME'], *splt)
        
        if 'split' in kwargs.keys():
            self.split = kwargs['split']
        else:
            self.split = False

        cpp_lib_dir = opj(self.cachedir, f'cpplib_tol{self.tol:.1f}_eps{self.eps:.1f}' + self.version + self.qe_version)
        if mpi.rank == 0:
            if not os.path.exists(cpp_lib_dir):
                os.makedirs(cpp_lib_dir)
        mpi.barrier()
        
        
        self.cacher_param = cachers.cacher_npy(cpp_lib_dir)
        self.fsky = self.get_fsky()
        self.fsky2, self.fsky3, self.fsky4 = self.fsky, self.fsky, self.fsky 
        # Cl weights used in the QE (either lensed Cls or grad Cls)
        try:
            self.cls_weights = self.param.ivfs.cl
        except AttributeError:
            self.cls_weights = self.param.ivfs.ivfs.cl

        # Grad cls used for CMB response
        self.cls_grad = self.param.cls_grad
        self.cpp_fid = self.param.cls_unl['pp']

        # qcls_ss (for get_mcn0_qe) is None if the param file does not define it for this qe_version
        if 'nocut' in qe_version:
            self.ivfs = self.param.ivfs_nocut
            self.qlms_dd = self.param.qlms_dd_nocut
            self.qcls_ss = getattr(self.param, 'qcls_ss_nocut', None)
        elif 'qeinh' in qe_version:
            self.ivfs = self.param.ivfs_nocut_inh
            self.qlms_dd = self.param.qlms_dd_nocut_inh
            self.qcls_ss = getattr(self.param, 'qcls_ss_nocut_inh', None)
        else:
            self.ivfs = self.param.ivfs
            self.qlms_dd = self.param.qlms_dd
            self.qcls_ss = getattr(self.param, 'qcls_ss', None)
        
        self._semi_rdn0 = None
        self.n0n1_libdir = n0n1_libdir
        
        if 'split' in kwargs.keys():
            i, j = kwargs['split']
            self.qlms_dd = self.param.qlms_dd_dict[f'{i}{j}']

    def libdir_sim(self, simidx):
        """Iterator directory of sim simidx: param.libdir_iterators(k, simidx, version, qe_version=, tol=, eps=, ...).

        qe_version, tol and eps are passed by name, so that param files whose libdir_iterators has no
        qe_version argument (but takes **kwargs) work too; they then ignore qe_version.
        """
        return self.param.libdir_iterators(self.k, simidx, self.version, qe_version=self.qe_version, tol=self.tol,
                                           eps=self.eps, lmax_unl=self.param.lmax_cmb_unl, split=self.split)

    def get_itlib_sim(self, simidx, tol=None, eps=None):
        """Iterator of sim simidx: param.get_itlib(k, simidx, version, qe_version=, tol=, epsilon=).

        split is passed only if set, as param files without splits do not take it.
        """
        kwargs = {} if self.split is False else {'split': self.split}
        return self.param.get_itlib(self.k, simidx, self.version, qe_version=self.qe_version,
                                    tol=self.tol if tol is None else tol, epsilon=self.eps if eps is None else eps, **kwargs)

    def cacher_sim(self, simidx):
        if self.cache_in_home is False:
            cacher = cachers.cacher_npy(opj(self.libdir_sim(simidx), 'cpplib'), verbose=self.verbose)
        else:
            simlib = self.libdir_sim(simidx).split('/')[-1]
            cacher_param_libdir = self.cacher_param.lib_dir
            cacher = cachers.cacher_npy(opj(cacher_param_libdir, simlib), verbose=self.verbose)
        return cacher

    def get_plm(self, simidx, itr, use_cache=True):
        if use_cache:
            cacher = cachers.cacher_npy(self.libdir_sim(simidx))
            fn = f"phi_plm_it{itr:03.0f}"
            if not cacher.is_cached(fn):
                plm = statics.rec.load_plms(self.libdir_sim(simidx), [itr])[0]
                cacher.cache(fn, plm)
            plm = cacher.load(fn)
            return plm
        else:
            return statics.rec.load_plms(self.libdir_sim(simidx), [itr])[0]

    def clear_hessian_cache(self, simidx, itr):
        """Save space on disk by deleting maps used for the L-BFGS iterations.
        /!| this will prevent you from making more iterations on the same simulation 
        since you will not have access to the gradient and residual vectors anymore
        """
        self.get_plm(simidx, itr, use_cache=True)
        lib_dir = self.libdir_sim(simidx)
        cacher = cachers.cacher_npy(lib_dir)
        fn = f"phi_plm_it{itr:03.0f}"
        assert cacher.is_cached(fn), f"phi_plm_it{itr:03.0f} not found in {lib_dir}"
        sk_fname = lambda k: os.path.join(lib_dir, 'hessian', 'rlm_sn_%s_%s' % (k, 'p'))
        yk_fname = lambda k: os.path.join(lib_dir, 'hessian', 'rlm_yn_%s_%s' % (k, 'p'))
        for i in range(itr):
            if cacher.is_cached(yk_fname(i)):
                print(f'Removing {yk_fname(i)}')
                cacher.remove(yk_fname(i))
            if cacher.is_cached(sk_fname(i)):
                print(f'Removing {sk_fname(i)}')
                cacher.remove(sk_fname(i))


    def get_plm_qe(self, simidx, use_cache=True, recache=False, verbose=True):

        if verbose:
            print('We get the QE qlms from ' + self.qlms_dd.lib_dir)
        
        if use_cache:
            cacher = cachers.cacher_npy(self.libdir_sim(simidx))
            fn = f"phi_plm_qe" + self.qe_version
            if not cacher.is_cached(fn) or recache:                
                plm = self.qlms_dd.get_sim_qlm(self.k, int(simidx)) 
                cacher.cache(fn, plm)
            plm = cacher.load(fn)
            return plm
        else:
            return self.qlms_dd.get_sim_qlm(self.k, int(simidx)) 

    def get_sim_plm(self, idx):
        """Returns the input plm, depending if it is a sims_ffp10, a npipe sim or other sim"""
        if type(self.param.sims).__name__ == 'smicaNPIPE_wTpmask30amin':
            return self.param.sims.get_sim_plm(idx)
        elif type(self.param.sims).__name__ == 'chwide_nilc':
            return self.param.sims.cmb_unl.get_sim_plm(idx)
        elif type(self.param.sims.sims_cmb_len).__name__ == 'cmb_len_ffp10':
            return planck2018_sims.cmb_unl_ffp10().get_sim_plm(idx)
        else:
            return self.param.sims.sims_cmb_len.get_sim_plm(idx)

    def get_plm_input(self, simidx, use_cache=False, recache=False):
        
        if not hasattr(self.param.sims, 'sims_cmb_len') or not hasattr(self.param.sims.sims_cmb_len, 'plm_shuffle') or self.param.sims.sims_cmb_len.plm_shuffle is None:
            shuffled_idx = simidx
        else:
            shuffled_idx = self.param.sims.sims_cmb_len.plm_shuffle(simidx)

        if use_cache:
            cacher = cachers.cacher_npy(self.libdir_sim(simidx))
            fn = f"phi_plm_input"
            if not cacher.is_cached(fn) or recache:
                plm_in = alm_copy(self.get_sim_plm(shuffled_idx), mmaxin=None, lmaxout=self.lmax_qlm, mmaxout=self.mmax_qlm) # type: ignore
                cacher.cache(fn, plm_in)
            plm_in = cacher.load(fn)
            return plm_in
        else:
            return alm_copy(self.get_sim_plm(shuffled_idx), mmaxin=None, lmaxout=self.lmax_qlm, mmaxout=self.mmax_qlm) # type: ignore

    def get_fsky(self, recache=False):
        return self.param.qcls_dd.fskies[1234]

    def get_cl(self, alm, blm=None, lmax_out=None):
        if blm is None: blm = alm 
        return uhp.alm2cl(alm, blm, self.param.lmax_qlm, self.param.mmax_qlm, lmax_out)

    def almxfl(self, alm, cl):
        return uhp.almxfl(alm, cl, mmax = self.param.mmax_qlm, inplace=False)

    def get_cpp_input(self, simidx, recache=False, cache_plm=True):
        fn_cpp_in = 'cpp_input'
        cacher = self.cacher_sim(simidx)
        if not cacher.is_cached(fn_cpp_in) or recache:
            plmin = self.get_plm_input(simidx, recache=recache, use_cache=cache_plm)
            cpp_in = self.get_cl(plmin)
            cacher.cache(fn_cpp_in, cpp_in)
        cpp_in = cacher.load(fn_cpp_in)
        return cpp_in

    def get_cpp_itXinput(self, simidx, itr,  recache=False, cache_plm=True):
        fn = 'cpp_in_x_it{}'.format(itr)
        cacher = self.cacher_sim(simidx)
        if not cacher.is_cached(fn) or recache:
            plmin = self.get_plm_input(simidx, use_cache=cache_plm)
            plmit = self.get_plm(simidx, itr)
            cpp_itXin = self.get_cl(plmit, plmin)
            cacher.cache(fn, cpp_itXin)
        cpp_itXin = cacher.load(fn)
        return cpp_itXin
    
    def get_cpp_qeXinput(self, simidx, qe_version=None, recache=False, verbose=False, cache_plm=True):
        if qe_version == None:
            qe_version = self.qe_version
        fn = 'cpp_in_x_qe' + qe_version
        cacher = self.cacher_sim(simidx)
        if not cacher.is_cached(fn) or recache:
            plmin = self.get_plm_input(simidx, use_cache=cache_plm)
            plmqe = self.get_plm_qe(simidx, verbose=verbose)
            cpp_itXin = self.get_cl(plmqe, plmin)
            cacher.cache(fn, cpp_itXin)
        cpp_itXin = cacher.load(fn)
        return cpp_itXin

    def get_cpp(self, simidx, itr, sub_mf=False, splitMF=True, mf_sims=None, recache=False):
        """Returns unnormalized Cpp MAP 
        
            Args:
                simidx: index of simulation 
                itr: Iteration of the phi MAP 
                sub_mf: if true will subtract an estimate of the MAP MF from self.get_mf
                mf_sims: provides the index of sims to estimate the MF

        """
        fn_cpp_it = 'cpp_it_{}'.format(itr)
        if sub_mf:
            assert mf_sims is not None, "Please provide mf_sims"
            fn_cpp_it += "_submf" + splitMF * "_split_mf" + '_' + mchash(mf_sims)
        cacher = self.cacher_sim(simidx)
        if not cacher.is_cached(fn_cpp_it) or recache == True:
            plm = self.get_plm(simidx, itr)
            if sub_mf:
                if splitMF:
                    mf_sims_1 = mf_sims[::2]
                    mf_sims_2 =  mf_sims[1::2]
                    mf1 = self.get_mf(itr, mf_sims_1, simidx=simidx, use_cache=True, verbose=False)
                    mf2 = self.get_mf(itr, mf_sims_2, simidx=simidx, use_cache=True, verbose=False)
                    cpp = self.get_cl(plm-mf1, plm-mf2)
                else:
                    mf = self.get_mf(itr, mf_sims, simidx=simidx, use_cache=True, verbose=False)
                    plm -= mf
                    cpp = self.get_cl(plm)
            else:
                cpp = self.get_cl(plm)
            cacher.cache(fn_cpp_it, cpp)
        cpp = cacher.load(fn_cpp_it)
        return cpp


    def get_cpp_qe(self, simidx, mc_sims_mf=None, qeresp=None, splitMF=True, recache=False):
        """Get nomalized Cpp QE

            Args: 
                simidx: index of sim to consider
                qeresp: Response of the QE, if None use the default one given by get_qe_resp
        """
        if qeresp is None:
            #!FIXME: Check the version here to have the ivfs nocut in response
            qeresp = self.get_qe_resp(recache=recache)
        cppqe = self.get_cpp_qe_raw(simidx, splitMF, recache, mc_sims_mf) * utils.cli(qeresp)**2
        return cppqe

    def get_cpp_qe_raw(self, simidx, splitMF=True, recache=False, mc_sims_mf=None, fn_cpp_qe=None, verbose=False):
        """Returns unromalized Cpp QE"""
        
        if fn_cpp_qe is None:
            fn_cpp_qe = 'cpp_qe_raw' + splitMF*'_splitMF' + self.qe_version
            if mc_sims_mf is not None:
                fn_cpp_qe += ('_'+ mchash(mc_sims_mf))
        
        cacher = self.cacher_sim(simidx)
        
        if not cacher.is_cached(fn_cpp_qe) or recache:
            plmqe = self.get_plm_qe(simidx, verbose=verbose, recache=recache)
            # QE mean-field
            if splitMF:
                mcs = self.param.mc_sims_mf_it0 if mc_sims_mf is None else mc_sims_mf
                mf_sims_1 =  np.unique(mcs[::2])
                mf_sims_2 =  np.unique(mcs[1::2])
                mf0_1 = self.get_mf0(simidx, mf_sims=mf_sims_1, verbose=verbose)
                mf0_2 = self.get_mf0(simidx, mf_sims=mf_sims_2, verbose=verbose)
                cppqe = self.get_cl(plmqe - mf0_1, plmqe - mf0_2)
            else:
                mf0 = self.get_mf0(simidx, mf_sims=mc_sims_mf, verbose=verbose)  # None: default sims of get_mf0
                plmqe -= mf0  # MF-subtracted unnormalized QE
                cppqe = self.get_cl(plmqe)
            cacher.cache(fn_cpp_qe, cppqe)
        return cacher.load(fn_cpp_qe)

    def get_cpp_itmax(self, simidx, itmax):
        """Get Cpp at all iterations up to itmax"""
        cacher = self.cacher_sim(simidx)
        fn_cpp_it = lambda itr:  'cpp_it_{}'.format(itr)
        if np.any([not cacher.is_cached(fn_cpp_it(itr)) for itr in np.arange(itmax+1)]):
            plms = statics.rec.load_plms(self.libdir_sim(simidx), np.arange(itmax+1))
            for itr in np.arange(itmax+1):
                if not cacher.is_cached(fn_cpp_it(itr)):
                    _cpp = self.get_cl(plms[itr])
                    cacher.cache(fn_cpp_it(itr), _cpp)
        cpp = []
        for itr in np.arange(itmax+1):
            cpp.append(cacher.load(fn_cpp_it(itr)))
        return cpp   

    def get_mf0(self, simidx, mf_sims=None, verbose=False):
        """Get the QE mean-field"""

        _qlms_dd = self.qlms_dd
        if verbose:
            print(f'MF QE is computed from qlms in {_qlms_dd.lib_dir}')
        if mf_sims is None:
            mf_sims = np.unique(self.param.mc_sims_mf_it0 if not 'noMF' in self.version else np.array([]))
        else:
            mf_sims = np.unique(mf_sims)
        mf0 = _qlms_dd.get_sim_qlm_mf(self.k, mf_sims)  # Mean-field of the QE

        Nmf = len(mf_sims)
        for simid in np.atleast_1d(simidx):
            if simid in mf_sims:
                mf0 = (mf0 - _qlms_dd.get_sim_qlm(self.k, int(simid)) / Nmf) * (Nmf / (Nmf - 1))
                Nmf -= 1
        return mf0 

    def get_mf(self, itmax, mc_sims, simidx=None, use_cache=True, verbose=False, recache=False):
        """Get the mean field of the MAP, by averaging MAP estimates from a set simulations (caches the result).
            Adapted from plancklens.qest.get_sim_qlm_mf
            Args:
                itmax: Iteration of the MAP estimator
                mc_sims: simulation indices to use for the estimate.
                simidx: int or array containing indices of simulation to not take into account for the MF estimate

            Returns:
                plm_mf: Mean field plm 
        """
        this_mcs = np.unique(mc_sims)

        cacher = cachers.cacher_npy(self.cacher_param.lib_dir, verbose=verbose)
        def get_fn(mcs):
            fn = f'simMF_itr{itmax}_k{self.k}_{mchash(mcs)}'
            if self.split is not False:
                fn += f'_split{self.split}'
            return fn + '.fits'
        fn = get_fn(mc_sims)
        if not cacher.is_cached(fn) or recache:
            if verbose or self.verbose:
                print(f'Computing the MAP mean field {fn} in {cacher.lib_dir}')
            MF = np.zeros(hp.Alm.getsize(self.lmax_qlm), dtype=complex)
            if len(this_mcs) == 0: return MF
            for i, idx in utils.enumerate_progress(this_mcs, label='calculating MAP MF'):
                MF += self.get_plm(idx, itmax, use_cache=use_cache)
            MF = MF / len(this_mcs)
            cacher.cache(fn, MF)
        MF = cacher.load(fn)
        
        if simidx is not None:
            mc_sims_less = this_mcs
            for simid in np.atleast_1d(simidx):
                Nmf = len(mc_sims_less)
                if simid in this_mcs:
                    # We dont want to include the sim we consider in the mean-field.
                    if verbose:
                        print(f"Removing sim {simid} from MF estimate")
                    mc_sims_less = np.delete(mc_sims_less, np.where(mc_sims_less==simid))
                    fn = get_fn(mc_sims_less)
                    if not cacher.is_cached(fn) or recache:
                        MF = (Nmf * MF - self.get_plm(simid, itmax, use_cache=use_cache)) / (Nmf - 1.)
                        cacher.cache(fn, MF)
                    MF = cacher.load(fn)
        return MF
    
    def get_qe_resp(self, recache=False, resp_gradcls=None, lmax_qlm=None):
        """QE response, with the gradient-lensed (param.cls_grad) or lensed (param.cls_len) CMB spectra
        depending on resp_gradcls (default: use_grad_cls of the instance)"""
        #TODO: Implement the version to get the lmin_ivf=0 case

        if resp_gradcls is None:
            resp_gradcls = self.use_grad_cls
        if lmax_qlm is None:
            lmax_qlm = self.param.lmax_qlm

        fn_resp_qe = 'resp_qe_{}'.format(self.k) + self.qe_version + '_lmaxqlm{}'.format(lmax_qlm) * (lmax_qlm != self.param.lmax_qlm)
        # Files without suffix were computed with the grad cls whatever resp_gradcls
        fn_resp_qe += '_gradcls' if resp_gradcls else '_lencls'
        cacher = self.cacher_param

        fals =  {'tt': self.ivfs.get_ftl(), 'ee':self.ivfs.get_fel(), 'bb':self.ivfs.get_fbl()}
        if not cacher.is_cached(fn_resp_qe) or recache:
            try:
                lmax = self.ivfs.lmax
            except AttributeError:
                lmax = self.ivfs.lmax_fl
            cls_resp = self.cls_grad if resp_gradcls else self.param.cls_len
            R = qresp.get_response(self.k, lmax, 'p', self.cls_weights, cls_resp, fals, lmax_qlm=lmax_qlm)[0]
            cacher.cache(fn_resp_qe, R)
        R = cacher.load(fn_resp_qe)
        return R

    def get_map_resp(self, it=15, version=''):
        N0_biased, N1_biased_spl, r_gg_fid, r_gg_true = self.get_N0_N1_iter(itermax=it, version=version)
        return r_gg_fid

    def get_N0_N1_QE(self, normalize=True, resp_gradcls=None, n1fft=True, recache=False):
        """
        Get the QE N0 and N1 biases
        
        args:
            normalise: normalise by QE response 
            resp_gradcls: Use the grad lensed Cls in the response (default: use_grad_cls of the instance)
            n1fft: estimate the N1 bias with the fast FFT algorithm
            recache: recompute the cached terms and overwrite them
            ivfs: provide the filtering of the CMB maps
            version: customisation parmaeters for filetrings
            
        returns:
            N0: (un) normalised N0 bias
            N1 (un) normalised N1 bias
        """
        
        version = self.qe_version 
        ivfs = self.ivfs

        fal_sepTP = {
            'tt': ivfs.get_ftl(),
            'ee': ivfs.get_fel(),
            'bb': ivfs.get_fbl()}

        resp_qe = self.get_qe_resp(recache=recache, resp_gradcls=resp_gradcls)
        if self.n0n1_libdir is None:
            cacher = self.cacher_param
        else:
            cacher = cachers.cacher_npy(self.n0n1_libdir)
            
        fn_n0 = 'n0_qe_{}'.format(self.k) + version
        if not cacher.is_cached(fn_n0) or recache:
            print(f'Computing N0 {fn_n0}')
            cls_dat = {spec: utils.cli(fal_sepTP[spec]) for spec in ['tt', 'ee', 'bb']}
            # Spectra of the inverse-variance filtered maps
            # In general cls_ivfs = fal * dat_cls * fal^t, with a matrix product in T, E, B space
            cls_ivfs_sepTP = cls_dot([fal_sepTP, cls_dat, fal_sepTP], ret_dict=True)
            #FIXME: For Sep TP, check if it is ok to put the TE to zero
            # for joint TP, will have to get the ivfs.get_fal here 
            cls_ivfs_sepTP['te'] = np.zeros_like(cls_ivfs_sepTP['ee'])
            NG, NC, NGC, NCG = nhl.get_nhl(self.k, self.k, self.cls_weights, cls_ivfs_sepTP, self.param.lmax_ivf, self.param.lmax_ivf,
                                    lmax_out=self.lmax_qlm)
            cacher.cache(fn_n0, NG)
        NG = cacher.load(fn_n0)
        
        if n1fft:
            dl = 50
            n1_Ls = np.arange(50, self.param.lmax_qlm , dl)
            # n1_fft builds the QE legs from the filter keys: keep only the fields of this QE
            # (e.g. a T filter adds T terms to the 'p_p' N1 through C^TE)
            fields = {'ptt': ['tt'], 'p_p': ['ee', 'bb'], 'p_eb': ['ee', 'bb']}.get(self.k, ['tt', 'ee', 'bb'])
            fal_n1 = {spec: fal_sepTP[spec] for spec in fields}
            # files without the suffix were computed with the T, E and B filters
            fn_n1 = 'n1_fft_qe_dl_{}_{}'.format(dl, self.k) + '_qefields' * (len(fields) < 3) + version

            if not cacher.is_cached(fn_n1) or recache:
                lib = n1_fft.n1_fft(fal_n1, self.cls_weights, self.cls_weights, np.copy(self.param.cls_unl['pp']), lminbox=50, lmaxbox=5000, k2l=None)
                n1 = np.array([lib.get_n1(self.k, L, do_n1mat=False)  for L in n1_Ls])
                _n1 = spline(n1_Ls, n1_Ls ** 2 * (n1_Ls * 1. + 1) ** 2 * n1 / resp_qe[n1_Ls]**2, k=2,s=0, ext='zeros') (np.arange(len(NG)))
                ls = np.arange(self.param.lmax_qlm + 1)
                _n1 *= utils.cli(ls *1. * (ls*1.+1.)) ** 2 * resp_qe[ls]**2
                cacher.cache(fn_n1, _n1)
            _n1 = cacher.load(fn_n1)

        else:
            n1lib = n1_lib.library_n1(cacher.lib_dir + version, self.cls_weights['tt'], self.cls_weights['te'], self.cls_weights['ee'], self.param.lmax_qlm)

            _n1 = n1lib.get_n1(self.k, 'p',  self.param.cls_unl['pp'], fal_sepTP['tt'], fal_sepTP['ee'], fal_sepTP['bb'], Lmax=self.param.lmax_qlm)

        if normalize is False:
            return NG, _n1
        else:
            return NG*utils.cli(resp_qe)**2, _n1*utils.cli(resp_qe)**2

    def get_iterbiases(self, lmin_ivf, lib_dir, use_grad_cls=None):
        """IterativeBiases instance for this param file.

        The noise is the param file cls_noise_fid (beam-deconvolved noise spectra) if defined,
        otherwise a white noise of level nlev_t, nlev_p with the param file beam.
        Results with cls_noise_fid are cached in a subdirectory of lib_dir labelled by the noise hash.
        With use_grad_cls (default: that of the instance), N0 and N1 are normalised with gradient-lensed
        spectra (see IterativeBiases).
        The delensing goes up to the lmax_qlm of the param file, as in the MAP iterations.
        """
        if use_grad_cls is None:
            use_grad_cls = self.use_grad_cls
        cls_noise_fid = getattr(self.param, 'cls_noise_fid', None)
        if cls_noise_fid is not None:
            lmax = np.max(self.param.lmax_ivf)
            lib_dir = opj(lib_dir, 'nlfid_' + compute_hash(cls_noise_fid, lmax, ['tt', 'ee', 'bb'])[:10])
        return IterativeBiases(self.param.nlev_t, self.param.nlev_p, self.param.beam, lmin_ivf, self.param.lmax_ivf,
                               self.param.lmax_qlm, self.param.cls_unl, cls_noise_fid, lib_dir,
                               use_grad_cls=use_grad_cls, lmax_delens=self.param.lmax_qlm)

    def get_N0_N1_iter(self, itermax=15, version='', recache=False, normalize=True, use_grad_cls=None):
        """
        Wrapper for the iterbias class and get_n0n1 function
        Returns the biased N0 N1, computed using the fiducial CMB Cls.
        The noise is the param file cls_noise_fid if defined, otherwise white noise (see get_iterbiases).
        With use_grad_cls (default: that of the instance), N0 and N1 are normalised with the gradient-lensed
        spectra, like the QE in get_qe_resp.
        """
        #!FIXME: Get the N0 and N1 for lmin ivf no cut
        if self.n0n1_libdir is None:
            lib_dir = opj(self.TEMP, 'n0n1_iter'+version)
        else:
            lib_dir = self.n0n1_libdir

        if 'nocut' in version:
            lmin_ivf = 0
        else:
            lmin_ivf = self.param.lmin_ivf
        itbias = self.get_iterbiases(lmin_ivf, lib_dir, use_grad_cls=use_grad_cls)
        N0_biased, N1_biased, r_gg_fid, r_gg_true = itbias.get_n0_n1(self.k, itermax, None, None, version=version, recache=recache)
        if normalize is False:
            N0_biased *= r_gg_fid**2
            N1_biased *= r_gg_fid**2

        return N0_biased, N1_biased, r_gg_fid, r_gg_true

    def get_mf_resp_del(self, itmax=15):
        """Mean-field response of the estimator after itmax iterations (lenspyx.qest.qresp.get_mf_response).

        Uses the partially delensed CMB spectra of get_iterbiases, and the inverse of its noise spectra, which
        carry the lmin_ivf cut of each field (get_mf_response itself takes a single lmin_ivf).
        """
        from lenspyx.qest import qresp as qresp_lpx  # not in all lenspyx versions (e.g. 2.0.52)
        if self.n0n1_libdir is None:
            lib_dir = opj(self.TEMP, 'del_cls')
        else:
            lib_dir = self.n0n1_libdir

        itbias = self.get_iterbiases(self.param.lmin_ivf, lib_dir, use_grad_cls=False)  # no effect on delensed spectra; skips CAMB
        cls_del, _ = itbias.get_delensed_cls(self.k, itmax, None, None)
        lmax_sky = self.param.lmax_cmb_unl
        inoise_cls = {}
        for spec, cl in itbias.cls_noise_fid.items():
            inoise_cls[spec] = np.zeros(lmax_sky + 1)
            n = min(len(cl), lmax_sky + 1)
            inoise_cls[spec][:n] = utils.cli(cl[:n])
        return qresp_lpx.get_mf_response(self.k, nlev_t=self.param.nlev_t, beam=self.param.beam,
                                         lmax_ivf=int(np.max(self.param.lmax_ivf)), lmax_sky=lmax_sky, cls_unl=cls_del[-1],
                                         inoise_cls=inoise_cls, lmax_qlm=self.param.lmax_qlm)[0]

    def get_wf_fid(self, itermax=15, version=''):
        r"""Fiducial iterative Wiener filter.
        
        Normalisation of :math:`phi^{MAP}`
        :math:`\mathcal{W} = \frac{C_{\phi\phi, \mathrm{fid}}}{C_{\phi\phi, \mathrm{fid}} + 1/\mathcal{R}_L}`
 
        """
        if version == 'wN1_end':
            _, N1, resp_fid, _ = self.get_N0_N1_iter(itermax=itermax, version='')
            return self.cpp_fid[:self.lmax_qlm+1] * utils.cli(self.cpp_fid[:self.lmax_qlm+1] + utils.cli(resp_fid[:self.lmax_qlm+1]) + N1[:self.lmax_qlm+1])

        else:
            _, N1, resp_fid, _ = self.get_N0_N1_iter(itermax=itermax, version=version)
            return self.cpp_fid[:self.lmax_qlm+1] * utils.cli(self.cpp_fid[:self.lmax_qlm+1] + utils.cli(resp_fid[:self.lmax_qlm+1]))

    def get_wf_sim(self, simidx, itr, mf=False, mc_sims=None, recache=False, cache_plm=True):
        r"""Get the Wiener filter from the simulations.

        :math:`\hat \mathcal{W} = \frac{C_L{\phi^{\rm MAP} \phi{\rm in}}}{C_L{\phi^{\rm in} \phi{\rm in}}}`
        
        """
        fn = 'wf_sim_it{}'.format(itr)
        if mf:
            assert mc_sims is not None, "Please provide mc_sims"
            fn += '_mfsub_' + mchash(mc_sims)
        cacher = self.cacher_sim(simidx)
        if not cacher.is_cached(fn) or recache:
            if not mf:
                wf = self.get_cpp_itXinput(simidx, itr,cache_plm=cache_plm) * utils.cli(self.get_cpp_input(simidx, cache_plm=cache_plm)) / self.fsky2
            else:
                plmin = self.get_plm_input(simidx, use_cache=cache_plm)
                plm_mf = self.get_mf(itr, mc_sims, simidx, use_cache=True)
                plmit = self.get_plm(simidx, itr, use_cache=True) - plm_mf
                cpp_itXin = self.get_cl(plmit, plmin)
                wf = cpp_itXin * utils.cli(self.get_cpp_input(simidx, cache_plm=cache_plm)) / self.fsky2
            cacher.cache(fn, wf)
        return cacher.load(fn)

    def get_wf_eff(self, itmax_sims=15, itmax_fid=15, mf=False, mc_sims=None, version='', do_spline=True, lmin_interp=0, lmax_interp=None,  k=3, s=None, verbose=False, recache=False, nsims_max=None):
        """Effective Wiener filter averaged over several simulations
        We spline interpolate the ratio between the effective WF from simulations and the fiducial WF
        We take into account the sky fraction to get the simulated WFs
        
        Args:
            imin: Minimum index of simulations
            imax: Maximum index of simulations
            itmax_sims: Iteration of the MAP estimator
            itmax_fid: Iteration for the NO MAP theory computation

        Returns:
            wf_eff: Effective Wiener filter
            wfcorr_spl: Splined interpolation of the ratio between the effective and the fiducial Wiener filter
        
        """
        nsims = self.get_nsims_itmax(itmax_sims)
        if nsims_max is not None:
            nsims = min(nsims, nsims_max)
        tag = f"{self.k}_itsim{itmax_sims}_itfid{itmax_fid}_nsims{nsims}_mf{mf}" + (f"_{mchash(mc_sims)}" if mf else "")
        tag += f"_v{version}" + "_gradcls" * self.use_grad_cls + f"_spl{do_spline}_{lmin_interp}_{lmax_interp}_{k}_{s}" * do_spline
        fn_weff = "wf_eff_" + tag
        fn_wfspline = "wf_spline_" + tag
        if self.split is not False:
            fn_weff += f'_split{self.split}'
            fn_wfspline += f'_split{self.split}'
        if verbose:
            print(f'I use {nsims} sims to estimate the effective WF')
            print(fn_weff)
        if np.any([not self.cacher_param.is_cached(fn) for fn in [fn_weff, fn_wfspline]]) or recache:
            wf_fid = self.get_wf_fid(itmax_fid, version=version)
            wfsims_bias = np.zeros([nsims, len(wf_fid)])
            for isim in range(nsims):
                if verbose: print(f'wf eff {isim}/{nsims-1}')
                wfsims_bias[isim] = self.get_wf_sim(isim, itmax_sims, mf=mf, mc_sims=mc_sims, recache=recache) * utils.cli(wf_fid)
            wfcorr_mean = np.mean(wfsims_bias, axis=0)
            if do_spline:
                wfcorr_spl = np.zeros(len(wf_fid))
                if lmax_interp is None: lmax_interp=self.lmax_qlm
                ells = np.arange(lmin_interp, lmax_interp+1)
                wfcorr_spl[ells] = spline(ells, wfcorr_mean[ells], k=k, s=s)(ells)
            else:
                wfcorr_spl = wfcorr_mean
            wf_eff = wf_fid * wfcorr_spl
            self.cacher_param.cache(fn_weff, wf_eff)
            self.cacher_param.cache(fn_wfspline, wfcorr_spl)
        wf_eff = self.cacher_param.load(fn_weff)
        wfcorr_spl = self.cacher_param.load(fn_wfspline)
        return wf_eff[:self.lmax_qlm+1], wfcorr_spl

    def get_qe_resp_eff(self, simidxs, do_spline=True, lmin_interp=2, lmax_interp=None, k=3, s=None):
        """Get the effective QE response from several simulations
        args:
            simidxs: indices of simulations to average over
        returns:
            R_eff: effective QE response
        """
        R_eff = np.zeros(self.lmax_qlm+1)
        for simidx in simidxs:
            R_eff += self.get_qe_resp_for_sim(simidx)
        R_eff /= len(simidxs)
        if do_spline:
            resp_qe = self.get_qe_resp()
            R_spl = np.ones(self.lmax_qlm+1) * R_eff
            if lmax_interp is None: lmax_interp=self.lmax_qlm
            ells = np.arange(lmin_interp, lmax_interp+1)
            R_spl[ells] = resp_qe[ells] * spline(ells, R_eff[ells] * cli(resp_qe[ells]), k=k, s=s)(ells)
            R_eff = R_spl
        return R_eff
    
    def get_qe_resp_for_sim(self, simidx):
        """Get the QE response for a given simulation
        args:
            simidx: index of simulation
        returns:
            R_sim: QE response for the simulation
        """        
        cpp_in = self.get_cpp_input(simidx)
        cpp_qexin = self.get_cpp_qeXinput(simidx) / self.fsky
        R_sim = cpp_qexin * utils.cli(cpp_in)
        return R_sim

    # RDN0: wrappers of delensalot.biases.rdn0_lib

    def _map_rdn0(self, mcs, Nroll, rdn0tol=5.):
        return MapRdn0(self.k, self.param.suffix, self.version, mcs=mcs, Nroll=Nroll, rdn0tol=rdn0tol,
                       libdir_iterators=self.libdir_sim)

    def _qe_rdn0(self, Ndatasims=40, Nmcsims=100, Nroll=10, version=None):
        return QeRdn0(self.param, self.k, Ndatasims, Nmcsims, Nroll, version=self.version if version is None else version,
                      ivfs=self.ivfs, nhl_lib_dir=opj(self.cachedir, 'nhllib' + self.qe_version))

    def get_num_rdn0(self, itr=50, mcs=np.arange(0, 96), Nroll=8, rdn0tol=5.):
        """Number of sims, counted from sim 0, whose MAP RDN0 at iteration itr has been written."""
        rdn0 = self._map_rdn0(mcs, Nroll, rdn0tol)
        idx = 0
        while os.path.exists(rdn0.fn(idx, itr)):
            idx += 1
        return idx

    def get_R_eff(self, rfid=None, dospline=True, lmin_interp=0, lmax_interp=None, k=3, s=None, itr=None, itmax_fid=15, rdsims=None, mcs=np.arange(0, 96), Nroll=8, version='', rdn0tol=5.):
        """Effective MAP response at iteration itr, from the mean RDN0 of the sims rdsims (default: the sims
        from 0 whose RDN0 has been written). See rdn0_lib.effective_response; rfid defaults to get_map_resp."""
        if rdsims is None:
            rdsims = np.arange(self.get_num_rdn0(itr, mcs, Nroll, rdn0tol))
        if self.verbose:
            print(f'Effective response from the RDN0 of {len(rdsims)} sims')
        fn = 'rdn0_mean_{}_{}_Nroll{}_{}_{}'.format(self.k, itr, Nroll, mchash(rdsims), mchash(mcs)) + f'_rdn0tol{rdn0tol}' * (rdn0tol != 5)
        if not self.cacher_param.is_cached(fn):
            self.cacher_param.cache(fn, self._map_rdn0(mcs, Nroll, rdn0tol).get_mean_rdn0(itr, rdsims)[:self.lmax_qlm + 1])
        r_fid = self.get_map_resp(itmax_fid, version=version) if rfid is None else rfid
        return effective_response(self.cacher_param.load(fn), r_fid[:self.lmax_qlm + 1], self.fsky4,
                                  lmin_interp, lmax_interp, k, s, dospline)

    def get_qe_Reff(self, rfid=None, dospline=True, lmin_interp=0, lmax_interp=None, k=3, s=None,  Ndatasims=40, Nmcsims=100, Nroll=10):
        """Effective QE response, from the mean RDN0 of the sims 0 to Ndatasims - 1. See
        rdn0_lib.effective_response; rfid defaults to get_qe_resp."""
        fn = 'rdn0_mean_qe_{}_Nroll{}_Ndatasims{}_Nmcsims{}'.format(self.k, Nroll, Ndatasims, Nmcsims)
        if not self.cacher_param.is_cached(fn):
            self.cacher_param.cache(fn, self._qe_rdn0(Ndatasims, Nmcsims, Nroll).get_mean_rdn0(np.arange(Ndatasims))[:self.lmax_qlm + 1])
        r_fid = self.get_qe_resp() if rfid is None else rfid
        # no fsky division: rdn0_cs computes the QE RDN0 with plancklens qecl libraries, already divided by fsky
        return effective_response(self.cacher_param.load(fn), r_fid[:self.lmax_qlm + 1], 1.,
                                  lmin_interp, lmax_interp, k, s, dospline)

    def load_rdn0_map(self, idx, itr, mcs, Nroll, tol=5., rdn0tol=5., recache=False):
        """Unnormalised RDN0 of the MAP estimate of sim idx at iteration itr, with its ds and ss terms
        (see rdn0_lib.MapRdn0). tol is not used."""
        return self._map_rdn0(mcs, Nroll, rdn0tol).get_sim_rdn0(idx, itr, recache=recache)

    def get_rdn0_map(self, idx, itr, itmax_fid=15, normalize=True, rdsims=None, mcs=np.arange(0, 96), Nroll=8, rdn0tol=5., useReff=True,  Reff=None, lmin_interp=0, lmax_interp=None, k=3, s=None, version='', recache=False):
        """RDN0 of the MAP estimate of sim idx at iteration itr, divided by fsky4.

        If normalize, it is also divided by the square of Reff (default: get_R_eff), or of the fiducial
        MAP response at iteration itmax_fid if not useReff.
        """
        rdn0 = self.load_rdn0_map(idx, itr, mcs, Nroll, rdn0tol=rdn0tol, recache=recache)[0][:self.lmax_qlm + 1]
        if normalize:
            if not useReff:
                resp = self.get_map_resp(itmax_fid, version=version)
            elif Reff is None:
                resp = self.get_R_eff(lmin_interp=lmin_interp, lmax_interp=lmax_interp, k=k, s=s, itr=itr, itmax_fid=itmax_fid,
                                      rdsims=rdsims, mcs=mcs, Nroll=Nroll, version=version, rdn0tol=rdn0tol)
            else:
                resp = Reff
            rdn0 = rdn0 * utils.cli(resp[:self.lmax_qlm + 1]) ** 2
        return rdn0 / self.fsky4

    def get_semi_rdn0_qe(self, simidx):
        """Semi-analytical, unnormalised RDN0 of the QE of sim simidx (see rdn0_lib.QeRdn0.get_sim_semi_rdn0)."""
        if self._semi_rdn0 is None:
            self._semi_rdn0 = self._qe_rdn0()
        return self._semi_rdn0.get_sim_semi_rdn0(simidx)

    def get_mcn0_qe(self, Ndatasims=40, Nmcsims=100, Nroll=10, use_parfile=False, qcls_ss = None, use_old_files=False):
        """Unnormalised MC-N0 of the QE: twice the mean spectrum of QEs with legs on two different sims.

        By default, from qcls_ss (default: the param file qcls_ss) over the sims param.mc_sims_var.
        With use_old_files, from rdn0_cs (see rdn0_lib.QeRdn0.get_mcn0) with the sims Ndatasims to
        Ndatasims + Nmcsims - 1, or with the param file qcls_ss if use_parfile.
        """
        if use_old_files:
            return self._qe_rdn0(Ndatasims, Nmcsims, Nroll, version='').get_mcn0(use_parfile=use_parfile)
        if qcls_ss is None:
            qcls_ss = self.qcls_ss
        if qcls_ss is None:
            raise ValueError(f"the param file defines no qcls_ss library for qe_version '{self.qe_version}': "
                             "pass qcls_ss, or use use_old_files=True")
        if self.verbose:
            print(f'Using qcl library in {qcls_ss.lib_dir}')
        return 2 * qcls_ss.get_sim_stats_qcl(self.k, self.param.mc_sims_var).mean()

    def get_rdn0_qe(self, datidx, Ndatasims=40, Nmcsims=100, Nroll=10, use_qcl_dd=False):
        """Unnormalised RDN0 of the QE of sim datidx, with its ds and ss terms (see rdn0_lib.QeRdn0).

        The sims 0 to Ndatasims - 1 serve as data, the sims Ndatasims to Ndatasims + Nmcsims - 1 for the
        Monte-Carlo terms, paired by batches of Nroll.
        """
        if use_qcl_dd:
            raise NotImplementedError('use_qcl_dd was never implemented')
        return self._qe_rdn0(Ndatasims, Nmcsims, Nroll).get_sim_rdn0(datidx)

    def get_mcn1_qe(self, Ndatasims=40, Nmcsims=100, Nroll=10):
        """Unnormalised MC-N1 of the QE (see rdn0_lib.QeRdn0.get_mcn1)."""
        return self._qe_rdn0(Ndatasims, Nmcsims, Nroll).get_mcn1()

    def get_nsims_itmax(self, itmax):
        """Return the number of simulations reconstructed up to itmax"""
        nsim = 0
        while statics.rec.is_iter_done(self.libdir_sim(nsim), itmax):
            nsim+=1
        return nsim

    def get_idx_sims_done(self, itmax=15):
        isdone = [False]*5000
        for i in range(5000):
            isdone[i] = statics.rec.is_iter_done(self.libdir_sim(i), itmax)
        return isdone

    def maxiterdone(self, simidx):
        return statics.rec.maxiterdone(self.libdir_sim(simidx))

    def get_gauss_cov(self, version='', w=lambda ls : 1.,  edges=None, withN1=False, cosmicvar=True, QE_iter0=True, N0_map=None, N1_map=None, N0_qe = None, N1_qe = None):
        if N0_map is None:
            N0_map, _, _, _ = self.get_N0_N1_iter(15, version=version)
        if N1_map is None:
            _, N1_map, _, _ = self.get_N0_N1_iter(15, version=version)
        
        if N0_qe is None or N1_qe is None:
            if QE_iter0:
                # Takes the QE as the iteration 0 of iterative N0 and N1 (faster as N1 is from fft calc)
                # vs get_N0_N1_QE (SO wide p_p, lmax_ivf 3000, gradient-lensed responses): N1 agrees to ~1% and
                # N0 to 0.1% for L < 4000. Both follow use_grad_cls.
                _N0_qe, _N1_qe, _, _= self.get_N0_N1_iter(0, version=version)
            else:
                _N0_qe, _N1_qe = self.get_N0_N1_QE(normalize=True)
        N0_qe = _N0_qe if N0_qe is None else N0_qe
        N1_qe = _N1_qe if N1_qe is None else N1_qe

        ells = np.arange(self.lmax_qlm+1)
        cov_qe =  cli((2.*ells + 1.) * self.fsky4) * 2 * ((self.cpp_fid[:self.lmax_qlm+1]*cosmicvar + N0_qe[:self.lmax_qlm+1] + N1_qe[:self.lmax_qlm+1]*withN1) * w(ells))**2 
        cov_map = cli((2.*ells + 1.) * self.fsky4) * 2 * ((self.cpp_fid[:self.lmax_qlm+1]*cosmicvar + N0_map[:self.lmax_qlm+1] + N1_map[:self.lmax_qlm+1]*withN1) * w(ells))**2 
        if edges is not None:
            nbins = len(edges) - 1
            cov_qe_b = np.zeros(nbins)
            cov_map_b = np.zeros(nbins)

            for i in range(nbins):
                bins_l = edges[i]
                bins_u = edges[i+1]
                ii = np.where((ells >= bins_l) & (ells < bins_u))[0]
                cov_qe_b[i] = np.sum(cov_qe[ells[ii]]) / len(ii)**2
                cov_map_b[i] = np.sum(cov_map[ells[ii]])  / len(ii)**2
            return cov_qe_b, cov_map_b

        else:
            return cov_qe, cov_map

    def get_dcpp_qe_map(self, cppsim_shuffle, wf_eff, qe_resp_fid, Nsims, mf_sims, itr:int, plm_shuffle= None, do_bin=False, nbin:int=None, ellb=None, do_spline=False, edges=None, lmin=None, lmax=None, k=3, s=None, recache=False, sqrt_ratio=False, return_stat=False):
        """Cross-spectrum of two reconstructions with the same lensing field but different CMBs, over the
        input lensing spectrum, for the QE and the MAP: C_L^{10} / (R^2 C_L^{in}), R being the normalisation
        (qe_resp_fid for the QE, wf_eff for the MAP). Free of N0, this tests the normalisation and N1.

        Sim idx of cppsim_shuffle has the CMB of sim idx and the lensing field of sim plm_shuffle(idx); it is
        paired with sim plm_shuffle(idx) of this library. Each leg is mean-field subtracted, with half of
        mf_sims (MAP) or of param.mc_sims_mf_it0 (QE), leaving out both sims; the spectra are divided by fsky4.

        Args:
            cppsim_shuffle: cpp_sims_lib of the sims with shuffled lensing fields
            wf_eff: normalisation of the MAP (e.g. get_wf_eff)
            qe_resp_fid: normalisation of the QE (e.g. get_qe_resp)
            Nsims: uses the sims 0 to Nsims - 1 of cppsim_shuffle
            mf_sims: sims for the MAP mean fields
            itr: iteration of the MAP
            plm_shuffle: function mapping the sims (default: cppsim_shuffle.param.plm_shuffle)
            do_bin: bins the ratios with bnd(..., lmin, lmax, edges); nbin and ellb set the stats objects
            do_spline: returns splines (degree k, smoothing s) of the mean ratios between lmin and lmax; not with do_bin
            sqrt_ratio: takes the square root of the ratios: the correction to the normalisation of phi rather than of C_pp
            return_stat: returns the plancklens stats objects instead of their means

        Returns:
            the QE and MAP mean ratios (or stats objects, or splines)
        """
        assert not (do_bin and do_spline), "do_spline works on the unbinned ratios"
        if plm_shuffle is None:
            plm_shuffle = cppsim_shuffle.param.plm_shuffle
        mf_sims_1 = np.unique(mf_sims[::2])
        mf_sims_2 = np.unique(mf_sims[1::2])
        Nmf_qe = len(self.param.mc_sims_mf_it0)
        qe_mf_sims_1 = np.unique(self.param.mc_sims_mf_it0[:int(Nmf_qe/2)])
        qe_mf_sims_2 = np.unique(self.param.mc_sims_mf_it0[int(Nmf_qe/2):])

        if lmax is None: lmax = self.lmax_qlm
        if lmin is None: lmin = 2

        if do_bin:
            dcpp_10 = stats(nbin, xcoord=ellb, docov=True)
            dcpp_10_qe = stats(nbin, xcoord=ellb, docov=True)
        else:
            dcpp_10 = stats(lmax+1, xcoord=np.arange(lmax+1), docov=False)
            dcpp_10_qe = stats(lmax+1, xcoord=np.arange(lmax+1), docov=False)

        f = np.sqrt if sqrt_ratio else (lambda x: x)
        fn_cpp_map_cross = f"cpp_map_shufle_cross_it{itr}_{mchash(mf_sims)}"
        fn_cpp_qe_cross = f"cpp_qe_shufle_cross_{mchash(self.param.mc_sims_mf_it0)}"
        for idx in range(Nsims):
            cacher = cppsim_shuffle.cacher_sim(idx)
            if np.any([not cacher.is_cached(fn) for fn in [fn_cpp_map_cross, fn_cpp_qe_cross]]) or recache:
                if self.verbose:
                    print(f'Sim idx {idx}, sim shuffle {plm_shuffle(idx)}')
                both = [idx, plm_shuffle(idx)]
                plm1 = cppsim_shuffle.get_plm(idx, itr)
                plm0 = self.get_plm(plm_shuffle(idx), itr)
                plm_mf1 = self.get_mf(itr, mf_sims_1, simidx=both, use_cache=True, verbose=False)
                plm_mf2 = self.get_mf(itr, mf_sims_2, simidx=both, use_cache=True, verbose=False)
                plmqe1 = cppsim_shuffle.get_plm_qe(idx)
                plmqe0 = self.get_plm_qe(plm_shuffle(idx))
                plm_mf1_qe = self.get_mf0(both, mf_sims=qe_mf_sims_1)
                plm_mf2_qe = self.get_mf0(both, mf_sims=qe_mf_sims_2)
                cacher.cache(fn_cpp_map_cross, self.get_cl(plm1 - plm_mf1, plm0 - plm_mf2) / self.fsky4)
                cacher.cache(fn_cpp_qe_cross, self.get_cl(plmqe1 - plm_mf1_qe, plmqe0 - plm_mf2_qe) / self.fsky4)

            _cpp_in = cppsim_shuffle.get_cpp_input(idx)
            ratio_map = f(cacher.load(fn_cpp_map_cross) * cli(wf_eff**2) * cli(_cpp_in))
            ratio_qe = f(cacher.load(fn_cpp_qe_cross) * cli(qe_resp_fid**2) * cli(_cpp_in))
            if do_bin:
                dcpp_10.add(bnd(ratio_map, lmin, lmax, edges)[1])
                dcpp_10_qe.add(bnd(ratio_qe, lmin, lmax, edges)[1])
            else:
                dcpp_10.add(ratio_map[:lmax + 1])
                dcpp_10_qe.add(ratio_qe[:lmax + 1])

        if do_spline:
            ls = np.arange(lmin, lmax+1)
            dqe = spline(ls, dcpp_10_qe.mean()[ls], k=k, s=s)(np.arange(lmax+1))
            dmap = spline(ls, dcpp_10.mean()[ls], k=k, s=s)(np.arange(lmax+1))
            return dqe, dmap

        if return_stat:
            return dcpp_10_qe, dcpp_10
        return dcpp_10_qe.mean(), dcpp_10.mean()

    def get_delta_cpp(self, itr:int, lmin:int, lmax:int, edges:np.ndarray, wf_it:np.ndarray=None, Resp:np.ndarray=None, n1:np.ndarray=None, resp_n1:np.ndarray=None,  mcs:np.ndarray=np.arange(0, 40), mf_sims:np.ndarray=np.arange(0, 40), itmax_fid=15):
        r"""Get the bias Delta Cpp / Cpp from a set of simulations
        We compute the bias (C_L^{\hat \phi, \hat \phi} - RDN0 - N1) / C_L^{\phi_{in}, \phi_{in}} - 1
        with the semi-analytical RDN0 for the QE (itr = 0), and that of get_rdn0_map for the MAP.

        Args:
            itr: iteration index of the MAP estimator (0: QE)
            lmin: minimal L for the binning
            lmax: maximal L for the binning
            edges: Bin edges (None: no binning)
            wf_it: Wiener filter for the MAP normalisation (default: get_wf_fid at itmax_fid)
            Resp: Effective response (default: get_qe_resp for the QE, the fiducial MAP response at itmax_fid)
            n1: Unnormalised N1 (default: from get_N0_N1_QE for the QE, get_N0_N1_iter at itmax_fid for the MAP)
            resp_n1: response normalising n1 for the MAP (default: the fiducial MAP response at itmax_fid)
            mcs: indexes of simulation to use for bias estimate
            mf_sims: indexes of simulations to use for the mean field estimate
            itmax_fid: iteration of the fiducial MAP responses, N1 and Wiener filter

        Returns:
            delta_cpp: a planclens.utils.stats objects containing mean and variance of the bias  
        """ 
        if Resp is None:
            Resp = self.get_qe_resp() if itr == 0 else self.get_map_resp(itmax_fid)
        if itr == 0:
            if n1 is None:
                n1 = self.get_N0_N1_QE(normalize=False)[1]
        else:
            if resp_n1 is None:
                resp_n1 = self.get_map_resp(itmax_fid)
            if n1 is None:
                n1 = self.get_N0_N1_iter(itmax_fid, normalize=False)[1]
            if wf_it is None:
                wf_it = self.get_wf_fid(itmax_fid)

        if edges is None:
            delta_cpp = stats(self.lmax_qlm+1, xcoord=np.arange(self.lmax_qlm+1), docov=True)       
        else:
            nbin = len(edges)-1
            bl = edges[:-1];bu = edges[1:]
            ellb = 0.5 * bl + 0.5 * bu
            delta_cpp = stats(nbin, xcoord=ellb, docov=True)
            
        for idx in mcs:
            cpp_input = self.get_cpp_input(idx)

            if itr == 0:
                cpp_qe = self.get_cpp_qe_raw(idx, splitMF=True, recache=False)          
                rdn0_qe = self.get_semi_rdn0_qe(idx)
                dcpp = ((cpp_qe/self.fsky4 - rdn0_qe - n1) *utils.cli(Resp) **2 )*utils.cli(cpp_input) -1
            
            else:
                cpp_map = self.get_cpp(idx, itr, sub_mf=True, mf_sims=mf_sims, splitMF=True)
                RDN0_map  = self.get_rdn0_map(idx, itr =itr, Reff=Resp,  useReff=True)
                dcpp = (cpp_map*utils.cli(wf_it)**2 /self.fsky4 - RDN0_map - n1*utils.cli(resp_n1**2)) * utils.cli(cpp_input) - 1

            if edges is None:
                delta_cpp.add(dcpp)
            else:
                delta_cpp.add(bnd(dcpp,  lmin, lmax, edges)[1])

        return delta_cpp


    def get_resp_corr(self, wf_it, rfid, N0_map, N1_map, lmin, lmax, edges, use_rdn0=True, nsims=40, itr=50, sub_mf=True, mc_sims=np.arange(0, 40), k=5, s=None):
        """Correction of RDN0+N1 repsonse
        
        get_resp_corr: if true gives correction Estimate mean of Cpp normalisation R^2 or mean of the phi response R ?
        
        """
        bl = edges[:-1];bu = edges[1:]
        ellb = 0.5 * bl + 0.5 * bu
        nbin = len(edges) -1 
        bnd_map_rdrat =  stats(nbin, xcoord=ellb, docov=True)
        bnd_map_n0rat =  stats(nbin, xcoord=ellb, docov=True)

        for i in range(nsims):
            cpp_map = self.get_cpp(i, itr, sub_mf=sub_mf, mf_sims=mc_sims, splitMF=True)
            cpp_input = self.get_cpp_input(i)
            RDN0_map  = self.get_rdn0_map(i, itr =itr, Reff=rfid,  useReff=True)
            
            map_rd_rat = (cpp_map*utils.cli(wf_it)**2 /self.fsky4 - cpp_input) *cli(RDN0_map +N1_map)
            map_n0_rat = (cpp_map*utils.cli(wf_it)**2 /self.fsky4 - cpp_input) *cli(N0_map +N1_map)
            
            bnd_map_rdrat.add(bnd(map_rd_rat,  lmin, lmax, edges)[1])
            bnd_map_n0rat.add(bnd(map_n0_rat,  lmin, lmax, edges)[1])

        bias_map_resp  = spline(ellb, bnd_map_rdrat.mean(), k=k, s=s)(np.arange(self.lmax_qlm+1))
        bias_map_n0resp  = spline(ellb, bnd_map_n0rat.mean(), k=k, s=s)(np.arange(self.lmax_qlm+1))

        if use_rdn0:
            return bnd_map_rdrat, bias_map_resp
        else:
            return bnd_map_n0rat, bias_map_n0resp

    def get_sim_cov(self,  wf_it,  qe_resp, map_resp, N1_map, bias_map_resp, lmin, lmax, edges, nsims_qe=40, nsims_qe_rd=None, nsims_map=40, itr=50, sub_mf=True, mc_sims=np.arange(0, 40),  w= lambda ls: 1):
        """Get Clpp covariance matrix from a set of simulations
        
        Args: 
            mcs: indexes of simulation to use for covariance estimate
            edges: Bin edges
            w: Weighting of the Cls
            
        """
        bl = edges[:-1];bu = edges[1:]
        ellb = 0.5 * bl + 0.5 * bu
        nbin = len(edges) -1 

        bnd_map_rd =  stats(nbin, xcoord=ellb, docov=True)
        bnd_qe_rd =  stats(nbin, xcoord=ellb, docov=True)
        bnd_map =  stats(nbin, xcoord=ellb, docov=True)
        bnd_qe =  stats(nbin, xcoord=ellb, docov=True)

        if nsims_qe_rd is None: nsims_qe_rd=nsims_qe

        for i in range(nsims_map):
            _cpp_map = self.get_cpp(i, itr, sub_mf=sub_mf, mf_sims=mc_sims, splitMF=True)
            RDN0_map  = self.get_rdn0_map(i, itr =itr, Reff=map_resp,  useReff=True)
            
            cpp_map = _cpp_map*utils.cli(wf_it)**2 /self.fsky4
            cpp_map_rd = _cpp_map*utils.cli(wf_it)**2 /self.fsky4 - (RDN0_map+N1_map) * bias_map_resp

            bnd_map.add(bnd(cpp_map,  lmin, lmax, edges, weight=w)[1])
            bnd_map_rd.add(bnd(cpp_map_rd,  lmin, lmax, edges, weight=w)[1])
            
        for i in range(nsims_qe):
            _cpp_qe = self.get_cpp_qe_raw(i, splitMF=True)    
            
            cpp_qe =  (_cpp_qe/self.fsky4)*utils.cli(qe_resp) **2
        
            bnd_qe.add(bnd(cpp_qe,  lmin, lmax, edges, weight=w)[1])


        for i in range(nsims_qe_rd):
            _cpp_qe = self.get_cpp_qe_raw(i, splitMF=True)    
            rdn0_qe= self.get_rdn0_qe(i, 40, 100, 10)[0]
            
            cpp_qe_rd =  (_cpp_qe/self.fsky4 - rdn0_qe)*utils.cli(qe_resp) **2            
        
            bnd_qe_rd.add(bnd(cpp_qe_rd,  lmin, lmax, edges, weight=w)[1])   

        return bnd_qe.cov(), bnd_map.cov(), bnd_qe_rd.cov(), bnd_map_rd.cov()
