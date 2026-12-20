#!/usr/bin/env python

"""job_handler.py: This module collects the delensalot jobs. It receives the delensalot model build for the respective job. They all initialize needed modules and directories, collect the computing-jobs, and run the computing-jobs, with MPI support, if available.
"""
import logging
log = logging.getLogger(__name__)
from delensalot.utility import fiducial_spectra
from logdecorator import log_on_start, log_on_end
# from delensalot.config.etc import logger

from typing import List, Type, Union
import os
from os.path import join as opj
import datetime, getpass, copy

import numpy as np
import healpy as hp
from collections import UserDict

from plancklens.sims import planck2018_sims

from delensalot.core import mpi
from delensalot.core.mpi import check_MPI
from delensalot.core.opfilt.bmodes_ninv import template_dense, template_bfilt
from delensalot.core.QE import handler as QE_handler
from delensalot.core.MAP import handler as MAP_handler, functionforwardlist
from delensalot.core.MAP.context import get_computation_context, preserve_context

from delensalot.config.metamodel import DEFAULT_NotAValue
from delensalot.config.config_manager import get_config

from delensalot.utils import read_map, ztruncify, cli
from delensalot.utility.utils_hp import Alm, almxfl, alm_copy, gauss_beam, alm2cl, alm_copy_nd
from delensalot.utility import naming


class ConstantDict(UserDict):
    def __init__(self, value):
        super().__init__()
        self._value = value

    def __getitem__(self, key):
        return self._value

    def get(self, key, default=None):
        return self._value


# NOTE This is to generate all maps no matter the CMB estimator request
required_files_map = {
    'p_p': ['E', 'B'], 'p_eb': ['E', 'B'], 'peb': ['E', 'B'], 'p_be': ['E', 'B'], 'pee': ['E', 'B'],
    'ptt': ['T'],
    'p': ['T', 'E', 'B']}
required_files_map = ConstantDict(['T', 'E', 'B'])

class DataContainer:
    """Simulation generation Job. Generates simulations for the requested configuration.
        * If any libdir exists, then a flavour of data is provided. Therefore, can only check by making sure flavour == obs, and fns exist.
    """
    def __init__(self, data_source, estimator_key, idxs, idxs_mf, mask_fn, sky_coverage, data_key, lm_max_sky, noise_model=None):
        """ In this init we make the following checks:
         * (1) Does user provide obs data? Then DataContainer can be fully skipped
         * (2) Otherwise, check if files already generated (delensalot model may not know this, so need to search),
           * If so, update the simhandler with the respective libdirs and fns
           * If not,
             * generate the simulations
             * update the simhandler
        Directory names come from utility/naming.py; each sim directory carries a data.info with the exact
        parameters of its data, checked on reuse (B5a).
        """
        self.data_source = data_source
        self.estimator_key = estimator_key
        self.idxs = idxs
        self.idxs_mf = idxs_mf
        self.mask_fn = mask_fn
        self.sky_coverage = sky_coverage
        if sky_coverage == 'masked':
            assert os.path.isfile(mask_fn), "mask must be provided for sky_coverage = 'masked'"
        self.data_key = data_key
        if self.estimator_key == 'p':
            self.data_key = 'tp'
            # FIXME 
        self.lm_max_sky = lm_max_sky
        self.noise_model = noise_model

        ds = self.data_source
        if ds.flavour == 'obs' or np.all(ds.obs_lib.maps != DEFAULT_NotAValue): # (1)
            # Here, obs data is provided and nothing needs to be generated
            if np.all(ds.obs_lib.maps != DEFAULT_NotAValue):
                if mpi.rank==0: log.info('Will use data provided in memory')
            else:
                if mpi.rank==0: log.info('Will use obs data stored at {} with filenames {}'.format(ds.libdir, str(ds.fns)))
        else:
            if ds.flavour == 'sky':
                # Here, sky data is provided and obs needs to be generated
                self.libdir_sky = ds.libdir
                self.fns_sky = ds.fns
                sky_params = None   # NOTE external sky dirs are not ours to label
            else:
                # some flavour provided, and we need to generate the sky and obs maps from this.
                sky_ops = {op: info for op, info in ds.operator_info.items() if 'component' in info}   # chain order
                remap_geominfo = sky_ops['lensing']['geominfo'] if 'lensing' in sky_ops else sky_ops['birefringence']['geominfo']
                self.libdir_sky = naming.sim_sky_dir(ds.libdir_suffix, {op: info['component'] for op, info in sky_ops.items()},
                                                     fiducial_spectra.spectra_tag(ds.cls_lib.fid_info), ds.sky_lib.lm_max_sky,
                                                     remap_geominfo, ds.fixed_secondary_seed)
                sky_params = {
                    'libdir_suffix': ds.libdir_suffix,
                    'operator_order': ds.operator_order,
                    'spectra': ds.cls_lib.files,          # NOTE every spectrum file with its content hash -> spectra.<relpath> = <sha8>
                    **{f'{s}.{k}': v for s, d in ds.cls_lib.values.items() for k, v in d.items()},   # NOTE e.g. birefringence.alpha0 = <rad>
                    'lm_max_draw': ds.sky_lib.CMB_info['lm_max'],
                    'lm_max_sky': ds.sky_lib.lm_max_sky,
                    'fixed_secondary_seed': ds.fixed_secondary_seed,
                    **{f'{op}.{k}': info[k] for op, info in sky_ops.items()
                       for k in ('component', 'LM_max', 'lm_max', 'geominfo', 'epsilon', 'perturbative') if k in info},
                    **{f'{op}.cl_modifier_factor': ds.sec_info[op].get('cl_modifier_factor', 1.0) for op in sky_ops},
                }
                self.fns_sky = self.set_basename_sky()
                # NOTE for each operator, I need sec fns
                self.fns_sec = {}
                for op, operator_info in ds.operator_info.items():
                    self.fns_sec.update({op:{}})
                    if 'component' in operator_info:
                        for comp in operator_info['component']:
                            self.fns_sec[op][comp] = f'{op}_{comp}lm_{{}}.npy'

            tf_label = ds.obs_info.get('transfunction_label', DEFAULT_NotAValue)
            assert isinstance(tf_label, str), "obs_info['transfunction_label'] is required: readable name of the transfer function, e.g. 'gauss1.5'"
            rhits = ds.obs_info['noise_info'].get('rhits', None)
            rhits_hash = naming.content_hash(rhits) if rhits is not None else None   # NOTE file bytes (path) or array bytes
            self.libdir = naming.sim_obs_dir(self.libdir_sky, ds.nlev, tf_label, ds.geominfo, rhits_hash)
            obs_params = {
                'nlev': ds.nlev,
                'transfunction_label': tf_label,
                'transfunction': np.asarray(ds.obs_info['transfunction']),
                'geominfo': ds.geominfo,
                'noise_geominfo': ds.obs_info['noise_info'].get('geominfo'),
                **({'rhits': rhits_hash} if rhits_hash else {}),   # NOTE only when set, so existing obs dirs keep matching their data.info
            }
            self.fns = self.set_basename_obs()
            
            # in init, only rank 0 enters in first round to set dirs etc.. so cannot use bcast
            if mpi.rank == 0:
                if sky_params is not None:
                    naming.check_info(self.libdir_sky, 'sky', sky_params)
                naming.check_info(self.libdir, 'obs', obs_params)   # creates the dir if new
                if mpi.size > 1:
                    for dest in range(mpi.size):
                        if dest != mpi.rank:
                            mpi.send(1, dest=dest)
            else:
                mpi.receive(None, source=mpi.ANY_SOURCE)

            required_files = required_files_map.get(self.estimator_key, [])
            idxs_ = np.unique(np.concatenate([self.idxs, self.idxs_mf])).astype(int)
            def check_and_log(libdir, fns, data_type, _postrun_method=None):
                """function to check file existence; reads always go to disk (B5b), only the sky switch remains (generation-internal)"""
                if all(os.path.exists(opj(libdir, fns[f].format(idx))) for f in required_files for idx in idxs_):
                    if _postrun_method is not None:
                        _postrun_method()
                    if mpi.rank==0: log.info(f'will use {data_type} data at {libdir} with filenames {fns}')
                else:
                    if mpi.rank==0: log.info(f'{data_type} data will be stored at {libdir} with filenames {fns}')

            check_and_log(self.libdir, self.fns, "obs")
            if ds.flavour != 'sky':
                if all(os.path.exists(opj(self.libdir_sky, self.fns_sec[sec][component].format(idx))) for sec in self.fns_sec.keys() for component in self.fns_sec[sec] for idx in idxs_):
                    check_and_log(self.libdir_sky, self.fns_sky, "sky", self._postrun_sky)
                else:
                    if mpi.rank==0: log.info(f'sky data will be stored at {self.libdir_sky} with filenames {self.fns_sky}. All secondaries will be generated along the way')

        self.cls_lib = ds.cls_lib
        self.obs_lib = ds.obs_lib


    def set_basename_sky(self):
        return {'T': 'Talmsky_{}.npy', 'E': 'Ealmsky_{}.npy', 'B': 'Balmsky_{}.npy'}


    def set_basename_obs(self):
        return {'T': 'Talmobs_{}.npy', 'E': 'Ealmobs_{}.npy', 'B': 'Balmobs_{}.npy'}

    def _load(self, libdir, fns, idx, field):
        """generated data have one source of truth: the files on disk (B5b). field: 'temperature' -> T, 'polarization' -> [E, B]"""
        keys = ['E', 'B'] if field == 'polarization' else ['T']
        paths = [opj(libdir, fns[k].format(idx)) for k in keys]
        for p in paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"{p} is missing. Something went wrong before this point (generation?): fix that first.")
        alms = [np.load(p) for p in paths]
        return np.array(alms) if field == 'polarization' else alms[0]
    
    # @base_exception_handler
    @log_on_start(logging.DEBUG, "DataContainer.collect_jobs() started")
    @log_on_end(logging.DEBUG, "DataContainer.collect_jobs() finished: jobs={self.jobs}")
    def collect_jobs(self):
        jobs = list(range(len(['generate_sky', 'generate_obs'])))
        required_files = required_files_map.get(self.estimator_key, [])
        if np.all(self.data_source.maps == DEFAULT_NotAValue) and self.data_source.flavour != 'obs':
            idxs_ = np.unique(np.concatenate([self.idxs, self.idxs_mf])).astype(int)
            for taski, task in enumerate(['generate_sky', 'generate_obs']):
                _jobs = []

                if task == 'generate_sky':
                    for idx in idxs_:
                        missing_files = any(not os.path.isfile(opj(self.libdir_sky, self.fns_sky[f].format(idx))) for f in required_files) or any(not os.path.exists(opj(self.libdir_sky, fnsec[comp].format(idx))) for fnsec in self.fns_sec.values() for comp in fnsec.keys())
                        if missing_files:
                            _jobs.append(idx)
                
                if task == 'generate_obs':
                    for idx in idxs_:
                        missing_files = any(not os.path.isfile(opj(self.libdir, self.fns[f].format(idx))) for f in required_files)
                        if missing_files:
                            _jobs.append(idx)  

                jobs[taski] = _jobs
            self.jobs = jobs
        else:
            self.jobs = [[],[]]
        return self.jobs


    # @log_on_start(logging.DEBUG, "Sim.run() started")
    # @log_on_end(logging.DEBUG, "Sim.run() finished")
    def run(self):
        for taski, task in enumerate(['generate_sky', 'generate_obs']):
            for idx in self.jobs[taski][mpi.rank::mpi.size]:
                if task == 'generate_sky':
                    self.generate_sky(idx)
                if task == 'generate_obs':
                    self.generate_obs(idx)
                if np.all(self.data_source.obs_lib.maps == DEFAULT_NotAValue):
                    self.data_source.purgecache()
            mpi.barrier()   # NOTE all ranks must have written before anyone reads from disk
            if task == 'generate_sky' and self.data_source.flavour != 'obs' and np.all(self.data_source.maps == DEFAULT_NotAValue):
                self._postrun_sky()   # NOTE internal: obs are generated from the sky on disk, this is a switch to tell data source to read from disk now.


    def purgecache(self):
        self.data_source.purgecache()


    # @log_on_start(logging.DEBUG, "Sim.generate_sim(idx={idx}) started")
    # @log_on_end(logging.DEBUG, "Sim.generate_sim(idx={idx}) finished")
    def generate_sky(self, idx):
        for sec, secinfo in self.data_source.sec_info.items():
            # FIXME if there is cross-correlation between the components, we need to generate them together
            for comp in secinfo['component']:
                idx_sec = self.data_source.fixed_secondary_seed if self.data_source.fixed_secondary_seed is not None else idx
                if not os.path.exists(opj(self.libdir_sky, self.fns_sec[sec][comp].format(idx_sec))):
                    s = self.data_source.get_sim_sec(idx_sec, space='alm', secondary=sec, component=comp)
                    np.save(opj(self.libdir_sky, self.fns_sec[sec][comp].format(idx_sec)), s)

        for field in required_files_map.get(self.estimator_key, []):
            filepath = opj(self.libdir_sky, self.fns_sky[field].format(idx))
            if not os.path.exists(filepath):
                if field in ['E', 'B']:
                    EBsky = self.data_source.get_sim_sky(idx, spin=0, space='alm', field='polarization')
                    np.save(opj(self.libdir_sky, self.fns_sky['E'].format(idx)), EBsky[0])
                    np.save(opj(self.libdir_sky, self.fns_sky['B'].format(idx)), EBsky[1])
                    break
                if field == 'T':
                    Tsky = self.data_source.get_sim_sky(idx, spin=0, space='alm', field='temperature')
                    np.save(filepath, Tsky)


    # @log_on_start(logging.DEBUG, "Sim.generate_sim(idx={idx}) started")
    # @log_on_end(logging.DEBUG, "Sim.generate_sim(idx={idx}) finished")
    def generate_obs(self, idx):
        for field in required_files_map.get(self.estimator_key, []):
            filepath = opj(self.libdir, self.fns[field].format(idx))  
            if not os.path.exists(filepath):
                if field in ['E', 'B']:
                    EBobs = self.data_source.get_sim_obs(idx, spin=0, space='alm', field='polarization')
                    np.save(opj(self.libdir, self.fns['E'].format(idx)), EBobs[0])
                    np.save(opj(self.libdir, self.fns['B'].format(idx)), EBobs[1])
                    break

                if field == 'T':
                    Tobs = self.data_source.get_sim_obs(idx, spin=0, space='alm', field='temperature')
                    np.save(filepath, Tobs)

    def _postrun_sky(self):
        # NOTE if this class here decides to generate data, we need to update some parameters in the data_source object
        # NOTE if later reconstruction is run with the same config file, these updates also make sure they find the data without having to update the config file
        if not self.data_source.flavour in ['sky', 'obs'] and np.all(self.data_source.obs_lib.maps == DEFAULT_NotAValue):
            self.data_source.sky_lib.CMB_info['fns'] = self.fns_sky
            self.data_source.sky_lib.CMB_info['libdir'] = self.libdir_sky
            self.data_source.sky_lib.CMB_info['space'] = 'alm'
            self.data_source.sky_lib.CMB_info['spin'] = 0


        # NOTE for pri_lib we set the paths to the generated secondaries
        for op, opinfo in self.data_source.operator_info.items():
            if 'component' in opinfo:
                self.data_source.pri_lib.sec_info[op]['fn'] = self.fns_sec[op]
                self.data_source.pri_lib.sec_info[op]['libdir'] = self.libdir_sky
                self.data_source.pri_lib.sec_info[op]['space'] = 'alm'
                self.data_source.pri_lib.sec_info[op]['spin'] = 0
                self.data_source.pri_lib.sec_info[op]['lm_max'] = opinfo['lm_max']
                self.data_source.pri_lib.sec_info[op]['component'] = opinfo['component']


    def get_sim_sky(self, idx, space, field, spin):
        if self.data_source.flavour != 'pri':   # NOTE external sky data: as provided
            return self.data_source.get_sim_sky(idx=idx, space=space, field=field, spin=spin)
        assert space == 'alm', "sky data are stored as alms"
        return self._load(self.libdir_sky, self.fns_sky, idx, field)

    def get_sim_pri(self, idx, space, field, spin):
        return self.data_source.get_sim_pri(idx=idx, space=space, field=field, spin=spin)
    
    def get_sim_obs(self, idx, space, field, spin, lm_max=None):
        """Observed data band-limited to lm_max (default lm_max_sky), as alm or as map on the noise-model grid."""
        lm_max = lm_max or self.lm_max_sky
        if self.data_source.flavour != 'obs':   # NOTE generated: the files on disk
            alm = self._load(self.libdir, self.fns, idx, field)
        else:                                   # NOTE external data
            alm = self.data_source.get_sim_obs(idx=idx, space='alm', field=field, spin=0)
        alm = alm_copy_nd(alm, None, lm_max)
        if space == 'alm':
            return alm
        nside = self.noise_model.nside
        if field == 'polarization':
            return np.array(hp.alm2map_spin(alm, nside=nside, spin=2, lmax=lm_max[0], mmax=lm_max[1]))
        return hp.alm2map(alm, nside=nside, lmax=lm_max[0], mmax=lm_max[1]) 

    def get_sim_noise(self, idx, space, field, spin=2):
        return self.data_source.get_sim_noise(idx, spin=spin, space=space, field=field)
    
    def get_sim_sec(self, idx, space, secondary=None, component=None, return_nonrec=False):
        """true secondary input(s) from disk: one component, or all components of the secondary if None"""
        assert space == 'alm' and secondary is not None and not return_nonrec, "secondaries are stored as alms, per secondary"
        idx_sec = self.data_source.fixed_secondary_seed if self.data_source.fixed_secondary_seed is not None else idx
        comps = [component] if isinstance(component, str) else list(self.fns_sec[secondary])
        alms = [np.load(opj(self.libdir_sky, self.fns_sec[secondary][c].format(idx_sec))) for c in comps]
        return alms[0] if isinstance(component, str) else np.array(alms)
    
    def get_fidCMB(self, idx, component):
        return self.data_source.get_fidCMB(idx=idx, component=component)

    def get_fidsec(self, idx, secondary=None, component=None, return_nonrec=False):
        return self.data_source.get_fidsec(idx=idx, secondary=secondary, component=component, return_nonrec=return_nonrec)
    
    # compatibility with Plancklens
    def hashdict(self):
        return {}

    def get_sim_tmap(self, idx):
        obs = self.get_sim_obs(idx=idx, space='map', field='temperature', spin=0)
        return obs if self.footprint is None else np.array(obs * self.footprint)

    def get_sim_pmap(self, idx):
        obs = self.get_sim_obs(idx=idx, space='map', field='polarization', spin=2)
        return obs if self.footprint is None else np.array([o * self.footprint for o in obs])

    def get_data(self, idx, data_key=None):
        """Data vector [T, Q, U] (maps) or [T, E, B] (alm) for MAP, zeros for fields not in data_key.
        Representation follows the noise model: alm only for isotropic noise (full sky, homogeneous),
        otherwise maps on the noise grid with the binary footprint applied.
        Reading and band-limiting to lm_max_sky happen in get_sim_obs."""
        data_key_ = data_key or self.data_key
        if self.noise_model.is_isotropic:
            earr = np.zeros(shape=Alm.getsize(*self.lm_max_sky), dtype=complex)
            if data_key_ in ['p', 'eb', 'be']:
                return np.array([earr, *self.get_sim_obs(idx, 'alm', 'polarization', 0)])
            elif data_key_ in ['ee']:
                return np.array([earr, self.get_sim_obs(idx, 'alm', 'polarization', 0)[0], earr])
            elif data_key_ in ['tt']:
                return np.array([self.get_sim_obs(idx, 'alm', 'temperature', 0), earr, earr])
            elif data_key_ in ['tp']:
                return np.array([self.get_sim_obs(idx, 'alm', 'temperature', 0), *self.get_sim_obs(idx, 'alm', 'polarization', 0)])
            assert 0, f'data_key {data_key_} not implemented'
        else:
            if data_key_ in ['p', 'eb', 'be']:
                qu = np.array(self.get_sim_pmap(idx), dtype=float)
                return np.array([np.zeros_like(qu[0]), *qu])
            elif data_key_ in ['ee']:
                # FIXME E-only from Q/U maps needs an E/B projection, not just dropping U
                assert 0, "implement if needed"
            elif data_key_ in ['tt']:
                t = np.array(self.get_sim_tmap(idx), dtype=float)
                return np.array([t, np.zeros_like(t), np.zeros_like(t)])
            elif data_key_ in ['tp']:
                qu = np.array(self.get_sim_pmap(idx), dtype=float)
                t = np.array(self.get_sim_tmap(idx), dtype=float)
                return np.array([t, *qu])
            assert 0, f'data_key {data_key_} not implemented'

    @property
    def footprint(self):
        """Cached binary footprint from the NoiseModel (None = full sky). Applied to map data; idempotent."""
        if not hasattr(self, '_footprint'):
            self._footprint = self.noise_model.footprint
        return self._footprint

class DerotatedData:
    """View of a DataContainer for the QE only: Q/U rotated by -alpha-hat, alpha-hat from the pseudo-EB of the (masked) data.
    Removes the rotation-induced B before the lensing QE (no fake phi-hat from B = 2 alpha0 E). The QE handler adds alpha-hat back
    as the birefringence monopole (derot_monopole). Everything else is forwarded to the wrapped DataContainer."""
    def __init__(self, data_container, libdir, ell_range=(100, 1000)):
        self._dc = data_container
        self.derot_libdir = libdir
        self.derot_ell = tuple(ell_range)
        os.makedirs(libdir, exist_ok=True)

    def __getattr__(self, name):
        return getattr(self._dc, name)

    @staticmethod
    def _rotate_qu(qu, ang):
        # (Q + iU) -> exp(2i ang) (Q + iU), pixel-wise: exact for a uniform angle, commutes with the mask
        c, s = np.cos(2. * ang), np.sin(2. * ang)
        return np.array([c * qu[0] - s * qu[1], s * qu[0] + c * qu[1]])

    def _pseudo_eb_angle(self, qu):
        lmax = min(self.derot_ell[1] + 200, 3 * hp.npix2nside(qu[0].size) - 1)
        e, b = hp.map2alm_spin([qu[0], qu[1]], 2, lmax=lmax)
        l = np.arange(lmax + 1); w = 2 * l + 1; sel = (l >= self.derot_ell[0]) & (l <= self.derot_ell[1])
        return 0.25 * np.arctan2(2. * np.sum((w * hp.alm2cl(e, b))[sel]), np.sum((w * (hp.alm2cl(e) - hp.alm2cl(b)))[sel]))

    def alpha_hat(self, idx):
        """(alpha-hat [rad], sign of the derotation) for sim idx; the sign is the one that brings the pseudo-EB angle to ~0"""
        fn = opj(self.derot_libdir, f'alpha_hat_{idx}.npy')
        if not os.path.exists(fn):
            qu = np.array(self._dc.get_sim_pmap(idx), dtype=float)
            a = self._pseudo_eb_angle(qu)
            after = {s: abs(self._pseudo_eb_angle(self._rotate_qu(qu, -s * a))) for s in (1, -1)}
            sgn = min(after, key=after.get)
            log.info(f'derotation sim {idx}: alpha-hat {np.degrees(a):+.4f} deg, sign {sgn:+d}, after {np.degrees(after[sgn]):+.5f} deg '
                     f'(other sign {np.degrees(after[-sgn]):+.4f} deg)')
            tmp = fn[:-4] + f'_tmp{os.getpid()}.npy'
            np.save(tmp, np.array([a, sgn])); os.replace(tmp, fn)
        a, sgn = np.load(fn)
        return float(a), int(sgn)

    def get_sim_pmap(self, idx):
        a, sgn = self.alpha_hat(idx)
        return self._rotate_qu(np.array(self._dc.get_sim_pmap(idx), dtype=float), -sgn * a)

    def derot_monopole(self, idx):
        """what the derotation removed, as the beta (0,0) alm [rad sqrt(4 pi)]"""
        return self.alpha_hat(idx)[0] * np.sqrt(4. * np.pi)

    def hashdict(self):
        return {**self._dc.hashdict(), 'derotate_ell': self.derot_ell}
    
class QEScheduler:
    """Quadratic estimate lensing reconstruction Job. Performs tasks such as lensing reconstruction, mean-field calculation, and B-lensing template calculation.
    """
    @check_MPI
    def __init__(self, QE_job_desc, QE_searchs_desc, data_container):
        # NOTE plancklens uses get_sim_pmap() from data_container.
        # DataContainer updates the data_container object with the libdirs and fns if it generated simulations, so need to update this
        self.data_container = data_container

        self.tasks = QE_job_desc['tasks']
        self.idxs = QE_job_desc['idxs']
        self.idxs_mf = QE_job_desc['idxs_mf']

        # NOTE I want to have a QE search for each field
        for QE_search_desc in QE_searchs_desc.values():
            QE_search_desc['idxs_mf'] = self.idxs_mf
            QE_search_desc['QE_filterqest_desc']['data_container'] = self.data_container
        self.QE_searchs = [QE_handler.Base(**QE_search_desc) for name, QE_search_desc in QE_searchs_desc.items()]

        self.secondary2idx = {QE_search.secondary.ID: i for i, QE_search in enumerate(self.QE_searchs)}
        self.idx2secondary = {i: QE_search.secondary.ID for i, QE_search in enumerate(self.QE_searchs)}

        self.template_operator = QE_job_desc['template_operator'] # FIXME deal with this later
        
        # NOTE if there is no job in task "calc_fields", we can already init the filterqest
        if len(np.array([x for x in self.collect_jobs()[0].ravel() if x is not None]))==0:
            if len(self.data_container.collect_jobs()) == 0:
                for QE_search in self.QE_searchs:
                    QE_search.init_filterqest()


    def collect_jobs(self, recalc=False):
        jobs = list(range(len(self.tasks)))
        idxs_ = np.unique(np.concatenate([self.idxs, self.idxs_mf])).astype(int)
        for taski, task in enumerate(self.tasks):
            _jobs = []
            if task == 'calc_fields':
                for idx in idxs_: # data indices
                    _addindex = False
                    for Qi, QE_search in enumerate(self.QE_searchs): # each field has its own QE_search. # secondary indices
                        for ci, component in enumerate(QE_search.secondary.component): # component indices
                            if not QE_search.secondary.is_cached(idx, component, 'klm') or recalc:
                                _addindex = True
                    if _addindex: _jobs.append([idx for _ in range(len(self.QE_searchs))])
             
            if task == 'calc_meanfields':
                for idx in self.idxs:
                    _addindex = False
                    __jobs = []
                    for Qi, QE_search in enumerate(self.QE_searchs): # each field has its own QE_search
                        _addsecondary = False
                        for ci, component in enumerate(QE_search.secondary.component): # each field has n components #
                            if not QE_search.secondary.is_cached(idx, component, 'kmflm', suffix=f'__idxs{len(self.idxs_mf)}') or recalc:
                                _addsecondary = True
                                _addindex = True
                                # for idxqlms in self.idxs_mf:
                                #     field_fn = opj(QE_search.libdir, 'qlms_dd', QE_search.secondary.qlm_fns[component].format(idx=idx) if idx != -1 else 'dat_%s.fits'%self.k)
                        if _addsecondary: __jobs.append(idx)
                    if _addindex: _jobs.append(__jobs)

            # TODO later. If i add combinatorics here across all operators, could add this to the collect list.
            if task == 'calc_templates':
                assert 0, "not yet implemented"
                for idx in self.idxs:
                    for Qi, QE_search in enumerate(self.QE_searchs): # each field has its own QE_search
                        __jobs = []
                        for ci, component in enumerate(QE_search.secondary.components): # each field has n components # fn_mf = opj(self.libdir_QE, 'qlms_dd/simMF_k1%s_%s.fits' % (self.k, pl_utils.mchash(self.idxs_mf)))
                            tepmplate_fn = opj(QE_search.libdir, 'templates', QE_search.template.qmflm_fns[component])
                            if not os.path.isfile(tepmplate_fn) or recalc:
                                field_fn = opj(QE_search.libdir, 'qlms_dd', QE_search.secondary.qlm_fns[component].format(idx=idx) if idx != -1 else 'dat_%s.fits'%self.k)
                                if not os.path.isfile(field_fn) or recalc:
                                    pass
                                    # jobs.append(np.array(_jobs,dtype=float))
            jobs[taski] = np.array(_jobs, dtype=int)
        self.jobs = jobs
        if mpi.rank==0: log.info(f"QE jobs: {jobs}")
        return jobs


    def run(self, task=None):
        ctx, isnew = get_computation_context()
        if True: # 'triggers calc_cinv'
            self.init_QEsearchs()
                   
        tasks = self.tasks if task is None else [task]
        # NOTE step 0 is making sure I run get_qlm() for all indices needed, before calculating mean-field or similar
        for taski, task in enumerate(tasks):
            if mpi.rank==0: log.info(f"Starting QE task {task}")
            if task == 'calc_fields':
                for idxs in self.jobs[taski][mpi.rank::mpi.size]:
                    for seci, secidx in enumerate(idxs):
                        ctx.set(idx=secidx, idx2=secidx)
                        self.QE_searchs[seci].get_qlm(int(secidx))
                    if np.all(self.data_container.obs_lib.maps == DEFAULT_NotAValue):
                        self.data_container.data_source.purgecache()
                mpi.barrier()
                # NOTE This is awkward but need to get meanfield from rank 0 before get_est, as get_est uses the meanfield..
                # otherwise all ranks try calculating the meanfield at once.. Would be better to remove this whole "calc_meanfields" task.
                if 'calc_meanfields' in tasks:
                    for QE_search in self.QE_searchs: # NOTE I need this loop as plancklens calculates the MF simMF_hashcode which every rank will do if I don't restrict it to one rank
                        for ci, component in enumerate(QE_search.secondary.component):
                            if mpi.rank==0: QE_search.qlms.get_sim_qlm_mf(QE_search.estimator_key[component], self.idxs_mf)
                    mpi.barrier()

                    # FIXME calc_meanfield should be in jobs[1] .. this is quite unsafe
                    for idxs in self.jobs[1][mpi.rank::mpi.size]:
                        for QE_search in self.QE_searchs:
                            for ci, component in enumerate(QE_search.secondary.component):
                                ctx.set(idx=idxs[ci], idx2=idxs[ci]) # FIXME this looks strange for cross estimates...
                                qmf_lm = QE_search.get_qmflm(int(idxs[ci]), self.idxs_mf, component)
                                QE_search.secondary.cache_qmflm(qmf_lm, int(idxs[ci]), component=component, suffix=f'__idxs{len(self.idxs_mf)}')
                mpi.barrier()
                for idxs in self.jobs[taski][mpi.rank::mpi.size]:
                    for seci, secidx in enumerate(idxs):
                        ctx.set(idx=secidx, idx2=secidx)
                        self.QE_searchs[seci].get_est(int(secidx))


            if task == 'calc_meanfields':
                if mpi.rank==0: log.info(f"Starting QE task {task}")
                for idxs in self.jobs[taski][mpi.rank::mpi.size]:
                    for QE_search in self.QE_searchs:
                        for ci, component in enumerate(QE_search.secondary.component):
                            ctx.set(idx=idxs[ci], idx2=idxs[ci])
                            qmf_lm = QE_search.get_qmflm(int(idxs[ci]), self.idxs_mf, component)
                            QE_search.secondary.cache_qmflm(qmf_lm, int(idxs[ci]), component=component, suffix=f'__idxs{len(self.idxs_mf)}')
                            kmf_lm = QE_search.get_kmflm(int(idxs[ci]), self.idxs_mf, component)
                            QE_search.secondary.cache_kmflm(kmf_lm, int(idxs[ci]), component=component, suffix=f'__idxs{len(self.idxs_mf)}')
                mpi.barrier()


            # TODO later
            if task == 'calc_templates':
                if mpi.rank==0: log.info(f"Starting QE task {task}")
                assert 0, 'implement if needed'
                for idxs in self.jobs[taski][mpi.rank::mpi.size]:
                    # For each combination of operators, I want to build templates
                    # jobs list could come as [idx-delta,idx-beta,idx-deltabeta] for each idx
                    self.get_template(idx, operator_indexs)
                    if np.all(self.data_container.obs_lib.maps == DEFAULT_NotAValue):
                        self.data_container.purgecache()


    def get_qlm(self, idx, it=0, secondary=None, component=None):
        assert it == 0, 'QE does not have iterations, leave blank or set it=0'
        if secondary not in self.secondary2idx:
            print(f'secondary {secondary} not found. Available secondaries are: ', self.secondary2idx.keys())
            return np.array([[]])
        return self.QE_searchs[self.secondary2idx[secondary]].get_qlm(idx, component)
    

    def get_est(self, idx, it=0, secondary=None, component=None, subtract_meanfield=None, scale='k'):
        self.init_QEsearchs()
        if isinstance(it, (int,np.int64)):
            assert it == 0, 'QE does not have iterations, leave blank or set it=0'
        else:
            assert 0 in it, 'QE does not have iterations, leave blank or set it=0, not {}'
            return [self.get_est(idx, 0, secondary, component, subtract_meanfield, scale)]
        if secondary is None:
            return [self.QE_searchs[secidx].get_est(idx, component, subtract_meanfield, scale=scale) for secidx in self.secondary2idx.values()]
        if isinstance(secondary, list):
            return [self.QE_searchs[self.secondary2idx[sec]].get_est(idx, component, subtract_meanfield, scale=scale) for sec in secondary]
        if secondary not in self.secondary2idx:
            print('secondary not found. Available secondaries are: ', self.secondary2idx.keys())
            return np.array([[]])
        return self.QE_searchs[self.secondary2idx[secondary]].get_est(idx, component, subtract_meanfield, scale=scale)


    def get_template(self, idx, it=0, QE_perturbative=True, secondary=None, component=None, calc=False):
        assert it==0, 'QE does not have iterations, leave blank or set it=0'
        path = opj(self.QE_searchs[0].fq.libdir, 'template', f"template_sim{idx}_it{it}")
        if not os.path.isfile(path):
            if not self.QE_searchs[self.secondary2idx[secondary]].is_cached(self, idx, component, type='qlm'):
                if not calc:
                    print(f'cannot generate template as estimate of secondary {secondary} with idx {idx} not found, set calc=True to calculate')
                    return np.array([[]])
                self.get_est(idx, it, secondary, component)
            self.template_operator.set_field(idx, it)
            estCMB = self.get_wflm(idx, it)
            np.save(path, self.template_operator.act(estCMB))
        return self.template_operator.act(estCMB)


    def get_wflm(self, idx, it, lm_max):
        if it!=0:
            print('QE does not have iterations, leave blank or set it=0')
            return np.array([[]])
        return self.QE_searchs[0].get_wflm(idx, lm_max)


    def get_ivflm(self, idx, it, lm_max):
        if it!=0:
            print('QE does not have iterations, leave blank or set it=0')
            return np.array([[]])
        return self.QE_searchs[0].get_ivflm(idx, lm_max)
    

    def init_QEsearchs(self):
        __init = False
        first_rank = mpi.bcast(mpi.rank)
        for QE_search in self.QE_searchs:
            if 'qlms' not in QE_search.__dict__:
                __init = True
                break
        if __init:
            if first_rank == mpi.rank:
                mpi.disable()
                for QE_search in self.QE_searchs:
                    QE_search.init_filterqest()
                mpi.enable()
                [mpi.send(1, dest=dest) for dest in range(0,mpi.size) if dest!=mpi.rank]
            else:
                mpi.receive(None, source=mpi.ANY_SOURCE)
            for QE_search in self.QE_searchs:
                QE_search.init_filterqest()


    def maxiterdone(self, idx):
        return self.QE_searchs[0].isdone(idx)


    def get_qmflm(self, idx, idxs, it=0, secondary=None, component=None):
        assert it == 0, 'QE does not have iterations, leave blank or set it=0'
        if secondary not in self.secondary2idx:
            print(f'secondary {secondary} not found. Available secondaries are: ', self.secondary2idx.keys())
            return np.array([[]])
        return self.QE_searchs[self.secondary2idx[secondary]].get_qmflm(idx=idx, idxs=idxs, component=component)


    def get_kmflm(self, idx, idxs, it=0, secondary=None, component=None):
        assert it == 0, 'QE does not have iterations, leave blank or set it=0'
        if secondary not in self.secondary2idx:
            print(f'secondary {secondary} not found. Available secondaries are: ', self.secondary2idx.keys())
            return np.array([[]])
        return self.QE_searchs[self.secondary2idx[secondary]].get_kmflm(idx=idxs, idxs_mf=idxs, component=component)


class MAPScheduler:
    MAP_minimizer: MAP_handler.Minimizer
    def __init__(self, idxs, idxs_mf, data_container, QE_searchs, tasks, MAP_minimizer):
        self.data_container = data_container

        self.idxs = idxs
        self.idxs_mf = idxs_mf
        self.QE_searchs: QE_handler.Base = QE_searchs

        self._sec2idx = {QE_search.secondary.ID: i for i, QE_search in enumerate(self.QE_searchs)}
        self._seclist = list(self._sec2idx.keys())

        self.MAP_minimizer: MAP_handler.Minimizer = MAP_minimizer
        self.tasks = tasks

        # NOTE this conflicts with setting idx via ctx later during run. At init, context is not set yet, so copyQEtoDirectory will not work
        # for idx in self.idxs:
        #     if np.all([self.QE_searchs[0].isdone(idx, comp)==0 for comp in self.QE_searchs[0].secondary.component]):
        #         if mpi.rank == 0:
        #             self.MAP_minimizer.copyQEtoDirectory(QE_searchs)


    def collect_jobs(self):
        ctx, isnew = get_computation_context()
        jobs = list(range(len(self.tasks)))
        for taski, task in enumerate(self.tasks):
            _jobs = []
            if task == 'calc_fields':
                for idxi, idx in enumerate(self.idxs):
                    ctx.set(idx=idx, idx2=idx)
                    if self.MAP_minimizer.maxiterdone() < self.MAP_minimizer.itmax:
                        _jobs.append(idx)
                jobs[taski] = _jobs
        self.jobs = jobs
        return jobs


    def run(self):
        ctx, isnew = get_computation_context()
        for taski, task in enumerate(self.tasks):
            log.info('MAPScheduler {}, MAP task {} started, jobs: {}'.format(mpi.rank, task, self.jobs[taski][mpi.rank::mpi.size]))
            if task == 'calc_fields':
                self.init_QEsearchs() # NOTE this is not optional, as copyQEtoDirectory needs QE to be initialized for every single rank.
                for idx in self.jobs[taski][mpi.rank::mpi.size]: # NOTE every rank takes care of its own indices
                    if np.all([self.QE_searchs[0].isdone(idx, comp)==0 for comp in self.QE_searchs[0].secondary.component]):
                        ctx.set(idx=idx, idx2=idx)
                        self.MAP_minimizer.copyQEtoDirectory(self.QE_searchs)
                for idx in self.jobs[taski][mpi.rank::mpi.size]:
                    ctx.set(idx=idx, idx2=idx)
                    print('MAPScheduler {}, MAP task {} running idx {}'.format(mpi.rank, task, idx))
                    self.MAP_minimizer.get_est(self.MAP_minimizer.itmax)

        #NOTE resetting context to first idx - for application level
        ctx.set(idx=min(self.idxs), idx2=min(self.idxs))


    def get_est(self, idx, it=None, secondary=None, component=None, scale='k', subtract_QE_meanfield=True, calc_flag=False, idx2=None):
        # Check here maxiterdone for that index, and return zero array if N/A

        ctx, isnew = get_computation_context()
        ctx.set(idx=idx, idx2=idx)
        maxiterdone_ = self.MAP_minimizer.maxiterdone()
        if maxiterdone_ == -1:
            print(f"idx {idx} has no available estimates. returning empty array")
            return [np.array([[]])]
        if isinstance(secondary, str) and secondary not in self._seclist:
            print('Secondary not found. Available secondaries are:', self._seclist)
            return [np.array([[]])]
        if it is None:
            it = self.MAP_minimizer.maxiterdone()

        for idx_ in self.idxs:
            ctx.set(idx=idx_, idx2=idx_)
            self.MAP_minimizer.copyQEtoDirectory(self.QE_searchs)
        ctx.set(idx=idx, idx2=idx)
        def get_map_est(it_):
            return self.MAP_minimizer.get_est(it_, secondary, component, scale, calc_flag)

        if isinstance(it, (list, np.ndarray)):
            it = np.array(it)
        return get_map_est(it)


    def get_qlm(self, idx, it, secondary=None, component=None, idx2=None):
        assert it==0, 'QLM only available for QE, set it=0'
        ctx, isnew = get_computation_context()
        ctx.set(idx=idx, idx2=idx)
        if secondary is None:
            return [self.QE_searchs[self._sec2idx[QE_search.ID]].get_qlm(idx, component) for QE_search in self.QE_searchs]
        return self.QE_searchs[self._sec2idx[secondary]].get_qlm(idx, component)


    # TODO implement accessing mf across it, and on-the-fly/access file if not available
    def get_meanfield(self, idx, it=None, secondary=None, component=None, idx2=None):
        ctx, isnew = get_computation_context()
        ctx.set(idx=idx, idx2=idx)
        return self.get_gradient_meanfield(idx, it, secondary=None, component=None, idx2=None)


    def get_template(self, idx, it, QE_perturbative=True, secondary=None, component=None, idx2=None, order='reversed'):
        ctx, isnew = get_computation_context()
        ctx.set(idx=idx, idx2=idx2 or idx)
        return self.MAP_minimizer.get_template(it, QE_perturbative, secondary, component, order=order)

    @preserve_context
    def get_wflm(self, idx, it=None, lm_max=None, idx2=None):
        # NOTE currently no support for list of secondary or it
        if it==None: it = self.maxiterdone()
        if it==0:
            return self.QE_searchs[0].get_wflm(idx, lm_max=lm_max)
        ctx, _ = get_computation_context()  # NOTE getting the singleton instance for MPI rank
        ctx.set(idx=idx)
        ret = self.MAP_minimizer.get_wflm(it)
        return ret


    def get_ivflm(self, idx, it=0, idx2=None):
        # NOTE currently no support for list of secondary or it
        if it==0:
            return self.QE_searchs[0].get_ivflm(idx)
        print('only available for QE, set it=0')

    @preserve_context
    def get_ivfreslm(self, idx, it=None, idx2=None):
        ctx, _ = get_computation_context()
        stash = ctx.idx, ctx.idx2, ctx.component
        ctx.set(idx=idx)
        # NOTE currently no support for list of secondary or it
        if it==None: it = self.maxiterdone()
        if it==0:
            print('only available for MAP, set it>0')
        ret = self.MAP_minimizer.get_ivfreslm(it)
        ctx.set(idx=stash[0], idx2=stash[1], component=stash[2])
        return ret

    @preserve_context
    def maxiterdone(self, idx=None):
        ctx, _ = get_computation_context()
        buff = []
        idxs_ = self.idxs if idx is None else [idx]
        for idx in idxs_:
            ctx.set(idx=idx, idx2=idx)
            buff.append(self.MAP_minimizer.maxiterdone())
        return min(buff)
    
    @preserve_context
    def get_gradient_quad(self, idx, it, secondary=None, component=None, idx2=None):
        ctx, _ = get_computation_context()
        ctx.set(idx=idx, secondary=secondary, component=component, idx2=idx2)
        return self.MAP_minimizer.get_gradient_quad(it=it)
    
    @preserve_context
    def get_gradient_total(self, idx, it, secondary=None, component=None, idx2=None):
        ctx, _ = get_computation_context()
        ctx.set(idx=idx, secondary=secondary, component=component, idx2=idx2)
        return self.MAP_minimizer.get_gradient_total(it=it)
    
    @preserve_context
    def get_gradient_prior(self, idx, it, secondary=None, component=None, idx2=None):
        ctx, _ = get_computation_context()
        ctx.set(idx=idx, secondary=secondary, component=component, idx2=idx2)
        return self.MAP_minimizer.get_gradient_prior(it=it)
    
    @preserve_context
    def get_gradient_meanfield(self, idx, it, idxs, secondary=None, component=None, idx2=None, scale='k'):
        ctx, _ = get_computation_context()
        ctx.set(idx=idx, secondary=secondary, component=component, idx2=idx2)
        return self.MAP_minimizer.get_gradient_meanfield(it=it, idxs=idxs, secondary=secondary, component=component, scale=scale)
    
    @preserve_context
    def get_likelihood_curvature(self, idx, it, secondary=None, component=None, idx2=None):
        ctx, _ = get_computation_context()
        ctx.set(idx=idx, secondary=secondary, component=component, idx2=idx2)
        return self.MAP_minimizer.get_likelihood_curvature(it=it)
    

    def __getattr__(self, name):
        # Forward the method call to the minimizer
        def method_forwarder(*args, **kwargs):
            if name in functionforwardlist and hasattr(self.MAP_minimizer, name):
                return getattr(self.MAP_minimizer, name)(*args, **kwargs)
            else:
                raise AttributeError(f"method {name} not found in MAP_minimizer")

        return method_forwarder


    def init_QEsearchs(self):
        __init = False
        first_rank = mpi.bcast(mpi.rank)
        if first_rank == mpi.rank:
            mpi.disable()
            for QE_search in self.QE_searchs:
                QE_search.init_filterqest()
            mpi.enable()
            [mpi.send(1, dest=dest) for dest in range(0,mpi.size) if dest!=mpi.rank]
        else:
            mpi.receive(None, source=mpi.ANY_SOURCE)
        for QE_search in self.QE_searchs:
            QE_search.init_filterqest()


class PhiAnalyser:
    """ This only works on Full sky.
    Phi analyser Job for calculating,
        * cross correlation,
        * cross correlation coefficient,
        * reconstruction bias,
        * empiric Wiener-filter.
    Data is stored in CLpp/
    """

    def __init__(self, dlensalot_model):
        super().__init__(dlensalot_model)
        self.its = np.arange(self.itmax)
        self.libdir_phianalayser = opj(self.TEMP, 'CL/{}'.format(self.k))
        if self.custom_WF_TEMP == self.libdir_phianalayser:
            # custom WF in fact is the standard WF
            self.custom_WF_TEMP = [None for n in np.arange(len(self.its))]
        else:
            self.WFemps = np.load(opj(self.custom_WF_TEMP,'WFemp_%s_simall%s_itall%s_avg.npy')%(self.k, len(self.idxs), len(self.its))) if self.custom_WF_TEMP else [None for n in np.arange(len(self.its))]
        self.tasks = ['calc_WFemp', 'calc_crosscorr', 'calc_reconbias', 'calc_crosscorrcoeff']
        
        if not(os.path.isdir(self.libdir_phianalayser)):
            os.makedirs(self.libdir_phianalayser, exist_ok=True)
        
        self.TEMP_WF = opj(self.libdir_phianalayser, 'WF')
        if not os.path.isdir(self.TEMP_WF):
            os.makedirs(self.TEMP_WF, exist_ok=True)
        self.TEMP_Cx = opj(self.libdir_phianalayser, 'Cx')
        if not os.path.isdir(self.TEMP_Cx):
            os.makedirs(self.TEMP_Cx, exist_ok=True)
        self.TEMP_Cxbias = opj(self.libdir_phianalayser, 'Cxb')
        if not os.path.isdir(self.TEMP_Cxbias):
            os.makedirs(self.TEMP_Cxbias, exist_ok=True)
        self.TEMP_Cccc = opj(self.libdir_phianalayser, 'Cccc')
        if not os.path.isdir(self.TEMP_Cccc):
            os.makedirs(self.TEMP_Cccc, exist_ok=True)

    def collect_jobs(self):
        _jobs, jobs = [], []
        for taski, task in enumerate(self.tasks):

            if task == 'calc_WFemp':
                fns = opj(self.TEMP_WF,'WFemp_%s_sim%s_it%s.npy')
                for idx in self.idxs:
                    for it in self.its:
                        if not os.path.isfile(fns%(self.k, idx, it)):
                            _jobs.append(idx)
                            break
       
            if task == 'calc_crosscorr':
                fns = opj(self.TEMP_Cx,'CLx_%s_sim%s_it%s.npy')
                for idx in self.idxs:
                    for it in self.its:
                        if not os.path.isfile(fns%(self.k, idx, it)):
                            _jobs.append(idx)
                            break
            
            if task == 'calc_reconbias':
                fns = opj(self.TEMP_Cxbias,'CLxb_%s_sim%s_it%s.npy')
                for idx in self.idxs:
                    for it in self.its:
                        if not os.path.isfile(fns%(self.k, idx, it)):
                            _jobs.append(idx)
                            break

            if task == 'calc_crosscorrcoeff':
                fns = opj(self.TEMP_Cccc,'CLccc_%s_sim%s_it%s.npy')
                for idx in self.idxs:
                    for it in self.its:
                        if not os.path.isfile(fns%(self.k, idx, it)):
                            _jobs.append(idx)
                            break
            jobs.append(_jobs)
        self.jobs = jobs


    def run(self):
        # Wait for everyone to finish previous job
        mpi.barrier()
        for taski, task in enumerate(self.tasks):
            if task == 'calc_WFemp':
                # First, calc for each simindex individually
                for idx in self.jobs[taski][mpi.rank::mpi.size]:
                    val = self._get_wienerfilter_empiric(idx, self.its)
                # Second, calc average WF, only let only one rank do this
                first_rank = mpi.bcast(mpi.rank)
                if first_rank == mpi.rank:
                    self.get_wienerfilter_empiric()
                    [mpi.send(1, dest=dest) for dest in range(0,mpi.size) if dest!=mpi.rank]
                else:
                    mpi.receive(None, source=mpi.ANY_SOURCE)

            if task == 'calc_crosscorr':
                for idx in self.jobs[taski][mpi.rank::mpi.size]:
                    for it in self.its:
                        self.get_crosscorrelation(idx, it, WFemps=self.WFemps)
                        self.get_autocorrelation(idx, it, WFemps=self.WFemps)
           
            if task == 'calc_reconbias':
                for idx in self.jobs[taski][mpi.rank::mpi.size]:
                    for it in self.its:
                        self.get_reconstructionbias(idx, it, WFemps=self.WFemps)

            if task == 'calc_crosscorrcoeff':  
                for idx in self.jobs[taski][mpi.rank::mpi.size]:
                    for it in self.its:
                        self.get_crosscorrelationcoefficient(idx, it, WFemps=self.WFemps)


    def get_crosscorrelation(self, idx, it, WFemps=None):
        TEMP_Cx = opj(self.libdir_phianalayser, 'Cx')
        fns = opj(TEMP_Cx,'CLx_%s_sim%s_it%s_customWF.npy') if self.custom_WF_TEMP else opj(TEMP_Cx,'CLx_%s_sim%s_it%s.npy')
        if not os.path.isfile(fns%(self.k, idx, it)):
            plm_est = self.get_plm_it(idx, [it])[0]
            plm_in = alm_copy(self.data_container.get_sim_phi(idx, space='alm'), None, self.lm_max_qlm[0], self.lm_max_qlm[1])
            if type(WFemps) != np.ndarray:
                WFemps = np.load(opj(self.TEMP_WF,'WFemp_%s_simall%s_itall%s_avg.npy')%(self.k, len(self.idxs), len(self.its))) 
            val = alm2cl(plm_est, plm_in, None, None, None)/WFemps[it]
            np.save(fns%(self.k, idx, it), val)
        return np.load(fns%(self.k, idx, it))


    def get_autocorrelation(self, idx, it, WFemps=None):
        # Note: this calculates auto of the estimate
        TEMP_Cx = opj(self.libdir_phianalayser, 'Cx')
        fns = opj(TEMP_Cx,'CLa_%s_sim%s_it%s_customWF.npy') if self.custom_WF_TEMP else opj(TEMP_Cx,'CLa_%s_sim%s_it%s.npy')
        if not os.path.isfile(fns%(self.k, idx, it)):
            plm_est = self.get_plm_it(idx, [it])[0]
            if type(WFemps) != np.ndarray:
                WFemps = np.load(opj(self.TEMP_WF,'WFemp_%s_simall%s_itall%s_avg.npy')%(self.k, len(self.idxs), len(self.its))) 
            val = alm2cl(plm_est, plm_est, None, None, None)/WFemps[it]**2
            np.save(fns%(self.k, idx, it), val)
        return np.load(fns%(self.k, idx, it))


    def get_reconstructionbias(self, idx, it, WFemps=None):
        TEMP_Cxbias = opj(self.libdir_phianalayser, 'Cxb')
        fns = opj(TEMP_Cxbias,'CLxb_%s_sim%s_it%s_customWF.npy') if self.custom_WF_TEMP else opj(TEMP_Cxbias,'CLxb_%s_sim%s_it%s.npy') 
        if not os.path.isfile(fns%(self.k, idx, it)):
            plm_est = self.get_plm_it(idx, [it])[0]
            plm_in = alm_copy(self.data_container.get_sim_phi(idx, space='alm'), None, self.lm_max_qlm[0], self.lm_max_qlm[1])
            if type(WFemps) != np.ndarray:
                WFemps = np.load(opj(self.TEMP_WF,'WFemp_%s_simall%s_itall%s_avg.npy')%(self.k, len(self.idxs), len(self.its))) 
            val = alm2cl(plm_est, plm_in, None, None, None) / alm2cl(plm_in, plm_in, None, None, None)/WFemps[it]
            np.save(fns%(self.k, idx, it), val)
        return np.load(fns%(self.k, idx, it))


    def get_crosscorrelationcoefficient(self, idx, it, WFemps=None):
        TEMP_Cccc = opj(self.libdir_phianalayser, 'Cccc')
        fns = opj(TEMP_Cccc,'CLccc_%s_sim%s_it%s_customWF.npy') if self.custom_WF_TEMP else opj(TEMP_Cccc,'CLccc_%s_sim%s_it%s.npy')
        if not os.path.isfile(fns%(self.k, idx, it)):
            # plm_QE = almxfl(self.qe.get_sim_qlm(idx), utils.cli(R))
            plm_est = self.get_plm_it(idx, [it])[0]
            plm_in = alm_copy(self.data_container.get_sim_phi(idx, space='alm'), None, self.lm_max_qlm[0], self.lm_max_qlm[1])
            if type(WFemps) != np.ndarray:
                WFemps = np.load(opj(self.TEMP_WF,'WFemp_%s_simall%s_itall%s_avg.npy')%(self.k, len(self.idxs), len(self.its))) 
            val = alm2cl(plm_est, plm_in, None, None, None)**2/(alm2cl(plm_est, plm_est, None, None, None)*alm2cl(plm_in, plm_in, None, None, None))
            np.save(fns%(self.k, idx, it), val)
        return np.load(fns%(self.k, idx, it))



    def get_wienerfilter_analytic(self, idx, it):
        assert 0, 'implement if needed'
        return None   
    

    def _get_wienerfilter_empiric(self, idx, its):
        ## per sim calculation, no need to expose this. Only return averaged result across all sims, which is the function without the pre underline: get_wienerfilter_empiric()
        fns = opj(self.TEMP_WF, 'WFemp_%s_sim%s_it%s.npy')
        WFemps = np.zeros(shape=(len(its), self.lm_max_qlm[0]+1))
        if not np.array([os.path.isfile(fns%(self.k, idx, it)) for it in its]).all():   
            plm_in = alm_copy(self.data_container.get_sim_phi(idx, space='alm'), None, self.lm_max_qlm[0], self.lm_max_qlm[1])
            plm_est = self.get_plm_it(idx, its)
            for it in its:       
                WFemps[it] = alm2cl(plm_in, plm_est[it], None, None, None)/alm2cl(plm_in, plm_in, None, None, None)
                np.save(fns%(self.k, idx, it), WFemps[it])
        for it in its:
            WFemps[it] = np.load(fns%(self.k, idx, it))
        return WFemps
    
    def get_wienerfilter_empiric(self):
        fn = opj(self.TEMP_WF,'WFemp_%s_simall%s_itall%s_avg.npy')
        if not os.path.isfile(fn%(self.k, len(self.idxs), len(self.its))):   
            WFemps = np.array([self._get_wienerfilter_empiric(idx, self.its) for idx in self.idxs])
            np.save(fn%(self.k, len(self.idxs), len(self.its)), np.mean(WFemps, axis=0))
        return np.load(fn%(self.k, len(self.idxs), len(self.its)))
        

class OBDBuilder:
    """OBD matrix builder Job. Calculates the OBD matrix, used to correctly deproject the B-modes at a masked sky.
    """
    @check_MPI
    def __init__(self, OBD_model):
        self.__dict__.update(OBD_model.__dict__)
        nivp = self._load_niv(self.nivp_desc)
        # self.nivp = ztruncify(nivp, self.zbounds)


    def _load_niv(self, niv_desc):
        n_inv = []
        for i, tn in enumerate(niv_desc):
            if isinstance(tn, list):
                n_inv_prod = read_map(tn[0])
                if len(tn) > 1:
                    for n in tn[1:]:
                        n_inv_prod = n_inv_prod * read_map(n)
                n_inv.append(n_inv_prod)
            else:
                n_inv.append(read_map(self._n_inv[i]))
        assert len(n_inv) in [1, 3], len(n_inv)
        return np.array(n_inv)


    def collect_jobs(self):
        jobs = []
        if not os.path.isfile(opj(self.libdir,'tniti.npy')):
            # This fakes the collect/run structure, as bpl takes care of MPI 
            jobs = [0]  
        self.jobs = jobs
        return jobs


    def run(self):
        # This fakes the collect/run structure, as bpl takes care of MPI 
        for job in self.jobs:
            bpl = template_bfilt(self.lmin_b, self.nivjob_geomlib, self.tr, _lib_dir=self.libdir)
            if not os.path.exists(self.libdir+ '/tnit.npy'):
                bpl._get_rows_mpi(self.nivp, prefix='')
            mpi.barrier()
            if mpi.rank == 0:
                if not os.path.exists(self.libdir+ '/tnit.npy'):
                    tnit = bpl._build_tnit()
                    np.save(self.libdir+ '/tnit.npy', tnit)
                else:
                    tnit = np.load(self.libdir+ '/tnit.npy')
                if not os.path.exists(self.libdir+ '/tniti.npy'):
                    if mpi.rank==0: log.info(tnit.shape)
                    log.debug('inverting')
                    tniti = np.linalg.inv(tnit + np.diag((1. / (self.nlev_dep / 180. / 60. * np.pi) ** 2) * np.ones(tnit.shape[0])))
                    np.save(self.libdir+ '/tniti.npy', tniti)
                    readme = '{}: tniti.npy. created from user {} using lerepi/delensalot with the following settings: {}'.format(getpass.getuser(), datetime.date.today(), self.__dict__)
                    with open(self.libdir+ '/README.txt', 'w') as f:
                        f.write(readme)
                else:
                    log.debug('Matrix already created')
        mpi.barrier()


class OverwriteAnafast:
    """Convenience class for overwriting method name
    """    

    def map2cl(self, *args, **kwargs):
        return hp.anafast(*args, **kwargs)


class MaskedLib:
    """Convenience class for handling method names
    """   
    def __init__(self, mask, cl_calc, lmax, lmax_mask):
        self.mask = mask
        self.cl_calc = cl_calc
        self.lmax = lmax
        self.lmax_mask = lmax_mask

    def map2cl(self, map):
        return self.cl_calc.map2cl(map, self.mask, self.lmax, self.lmax_mask)
