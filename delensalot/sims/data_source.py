"""sims/data_source.py: library for collecting and handling simulations. Eventually, delensalot needs a `get_sim_pmap()` and `get_sim_tmap()`, which are the maps of the observed sky. But data may come as cls, priensed alms, ..., . So this module allows to start analysis with,
    * cls,
    * alms_pri
    * alm_len + noise
    * obs_sky
    
and is a mapper between them, so that `get_sim_pmap()` and `get_sim_tmap()` always returns observed maps.
"""

import os
from os.path import join as opj
import numpy as np, healpy as hp
import copy

import hashlib
import logging
log = logging.getLogger(__name__)
from logdecorator import log_on_start, log_on_end

import lenspyx
from lenspyx.lensing import get_geom as lp_get_geom
from plancklens.sims import phas
from delensalot.core import cachers
from delensalot.config.metamodel import DEFAULT_NotAValue as DNaV

from delensalot.utility import fiducial_spectra
from delensalot.utility.utils_hp import Alm, almxfl, alm_copy
from delensalot.utils import load_file_wsec, cli
from delensalot.utility import naming
from delensalot.sims import operator_secondary

def check_dict(d):
    for key, val in d.items():
        if isinstance(val, dict) or isinstance(val, list) or isinstance(val, np.ndarray):
            if np.any(val == DNaV):
                assert 0, 'need to provide {}'.format(key)
        else:
            if val == DNaV:
                assert 0, 'need to provide {}'.format(key)

def contains_DNaV(d, ignore_keys=None):
    if ignore_keys is None:
        ignore_keys = set()
    
    if isinstance(d, dict):
        return any(
            key not in ignore_keys and contains_DNaV(v, ignore_keys)
            for key, v in d.items()
        )
    elif isinstance(d, list) or isinstance(d, np.ndarray):
        return any(v == DNaV for v in d)
    else:
        return d == DNaV


def klm2plm(klm, lmax):
    k2p = 0.5 * np.arange(lmax + 1) * np.arange(1, lmax + 2, dtype=float)
    return hp.almxfl(klm, cli(k2p))

def dlm2plm(dlm, lmax):
    assert 0, 'check factor'
    LL = np.arange(0,lmax+1,1)
    factor = np.sqrt(LL*(LL+1))
    return hp.almxfl(dlm, cli(factor))

def clk2clp(clk, lmax):
    assert 0, 'check factor'
    LL = np.arange(0,lmax+1,1)
    factor = (LL*(LL+1)/2)**2
    return hp.almxfl(clk, cli(factor))

def cld2clp(cld, lmax):
    assert 0, 'check factor'
    LL = np.arange(0,lmax+1,1)
    factor = LL*(LL+1)
    return hp.almxfl(cld, cli(factor))



class IsoWhiteNoise:
    # FIXME misleading naming. if noisemaps are passed, these are not necessarily iso. One way to refactor is to create a more generic class 'noise_map'.
    """class for generating very simple isotropic white noise
    """
    def __init__(self, geominfo=DNaV, noise_info=DNaV, libdir_suffix=DNaV):
        self.geominfo = geominfo
        if geominfo == DNaV:
            self.geominfo = ('healpix', {'nside':2048})
        self.geom_lib = get_geom(self.geominfo)
        if noise_info.get('libdir', DNaV) == DNaV:
            # NOTE phases are unit variance: path from geometry only, nlev untouched (B5a)
            self.libdir = naming.noise_phase_dir(libdir_suffix, self.geominfo)
            self.pix_lib_phas = phas.pix_lib_phas(self.libdir, 3, (self.geom_lib.npix(),))
            noise_info['libdir'] = DNaV # self.libdir
            noise_info['spin'] = 2
        else:
            if noise_info.get('fns', DNaV) == DNaV:
                assert 0, "must provide fns"
            assert 'spin' in noise_info, "must provide spin"
            noise_info.setdefault('libdir', opj(noise_info['libdir'], noise_info['fns']))
        self.noise_info = noise_info

        self.cacher = cachers.cacher_mem(safe=True)

    def get_sim_noise(self, idx, space, field, spin=2):
        """_summary_

        Args:
            idx (_type_): _description_
            space (_type_): _description_
            field (_type_): _description_
            spin (int, optional): _description_. Defaults to 2.

        Returns:
            _type_: _description_
        """        
        if space == 'alm' and spin == 2:
            assert 0, "I don't think you want qlms ulms."
        if field == 'temperature' and spin == 2:
            assert 0, "I don't think you want spin-2 temperature."
        if field == 'temperature' and 'T' not in self.noise_info['nlev']:
            assert 0, "need to provide T key in nlev"
        if field == 'polarization' and 'P' not in self.noise_info['nlev']:
            assert 0, "need to provide P key in nlev"
        fn = 'noise_space{}_spin{}_field{}_{}'.format(space, spin, field, idx)
        if not self.cacher.is_cached(fn):
            if self.noise_info['libdir'] == DNaV:
                if self.geominfo[0] == 'healpix':
                    vamin = np.sqrt(hp.nside2pixarea(self.geominfo[1]['nside'], degrees=True)) * 60
                else:
                    ## FIXME this is a rough estimate, based on total sky coverage / npix()
                    vamin =  np.sqrt(4*np.pi) * (180/np.pi) / self.geom_lib.npix() * 60
                if field == 'polarization':
                    noise1 = self.noise_info['nlev']['P'] / vamin * self.pix_lib_phas.get_sim(int(idx), idf=1)
                    noise2 = self.noise_info['nlev']['P'] / vamin * self.pix_lib_phas.get_sim(int(idx), idf=2) # TODO this always produces qu-noise in healpix geominfo?
                    noise = np.array([noise1, noise2])
                    if space == 'map':
                        if spin == 0:
                            alm_buffer = self.geom_lib.map2alm_spin(noise, spin=2, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                            noise1 = self.geom_lib.alm2map(alm_buffer[0], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                            noise2 = self.geom_lib.alm2map(alm_buffer[1], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                            noise = np.array([noise1, noise2])
                    elif space == 'alm':
                        noise = self.geom_lib.map2alm_spin(noise, spin=2, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                elif field == 'temperature':
                    noise = self.noise_info['nlev']['T'] / vamin * self.pix_lib_phas.get_sim(int(idx), idf=0)
                    if space == 'alm':
                        noise = self.geom_lib.map2alm(noise, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
            else:
                # FIXME similar to get_sim_obs, catch multiple maps in same .fits
                if field == 'polarization':
                    if self.noise_info['spin'] == 2:
                        noise1 = load_file_wsec(opj(self.noise_info['libdir'], self.noise_info['fns']['Q'].format(idx)))
                        noise2 = load_file_wsec(opj(self.noise_info['libdir'], self.noise_info['fns']['U'].format(idx)))
                    elif self.noise_info['spin'] == 0:
                        noise1 = load_file_wsec(opj(self.noise_info['libdir'], self.noise_info['fns']['E'].format(idx)))
                        noise2 = load_file_wsec(opj(self.noise_info['libdir'], self.noise_info['fns']['B'].format(idx)))
                    noise = np.array([noise1, noise2])
                    if self.noise_info['space'] == 'map':
                        if space == 'alm':
                            if self.noise_info['spin'] == 0:
                                noise1 = self.geom_lib.map2alm(noise[0], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                noise2 = self.geom_lib.map2alm(noise[1], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                noise = np.array([noise1, noise2])
                            elif self.noise_info['spin'] == 2:
                                noise = self.geom_lib.map2alm_spin(noise, spin=self.noise_info['spin'], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)  
                        elif space == 'map':
                            if self.noise_info['spin'] != spin:
                                if self.noise_info['spin'] == 0:
                                    alm_buffer1 = self.geom_lib.map2alm(noise[0], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                    alm_buffer2 = self.geom_lib.map2alm(noise[1], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                    noise = self.geom_lib.alm2map_spin([alm_buffer1,alm_buffer2], lmax=self.noise_info['lm_max'][0], spin=spin, mmax=self.noise_info['lm_max'][1], nthreads=4)
                                elif self.noise_info['spin'] == 2:
                                    alm_buffer = self.geom_lib.map2alm_spin(noise, spin=self.noise_info['spin'], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                    noise1 = self.geom_lib.alm2map(alm_buffer[0], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                    noise2 = self.geom_lib.alm2map(alm_buffer[1], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                    noise = np.array([noise1, noise2])
                    elif self.noise_info['space'] == 'alm':
                        if space == 'map':
                            if spin == 0:
                                noise1 = self.geom_lib.map2alm(noise[0], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                noise2 = self.geom_lib.map2alm(noise[1], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                noise = np.array([noise1, noise2])
                            elif spin == 2:
                                noise = self.geom_lib.alm2map_spin(noise, spin=spin, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)       
                elif field == 'temperature':
                    noise = np.array(load_file_wsec(opj(self.noise_info['libdir'], self.noise_info['fns']['T'].format(idx))))
                    if self.noise_info['space'] == 'map':
                        if space == 'alm':
                            noise = self.geom_lib.map2alm(noise, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                    elif self.noise_info['space'] == 'alm':
                        if space == 'map':
                            noise = self.geom_lib.alm2map(noise, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
            self.cacher.cache(fn, noise)  
        return self.cacher.load(fn)

class WhiteNoise:
    """White noise from unit-variance pixel phases, optionally modulated by relative hits.

    noise_info:
        nlev (dict):       {'T': muK-arcmin, 'P': muK-arcmin}, the level at rhits = 1
        rhits (optional):  relative hits (path to .npy/.fits or array, max 1). Noise map *= 1/sqrt(rhits),
                           0 where rhits = 0. Same convention as the analysis NoiseModel (N^-1 ∝ rhits).
        lm_max, libdir/fns/spin/space: as before (external noise maps via libdir + fns)
    """
    def __init__(self, geominfo=DNaV, noise_info=DNaV, libdir_suffix=DNaV):
        self.geominfo = geominfo
        if geominfo == DNaV:
            self.geominfo = ('healpix', {'nside':2048})
        self.geom_lib = get_geom(self.geominfo)
        self.noise_weight = self._load_noise_weight(noise_info.get('rhits', None))
        if noise_info.get('libdir', DNaV) == DNaV:
            # NOTE phases are unit variance: path from geometry only, nlev and rhits untouched (B5a)
            self.libdir = naming.noise_phase_dir(libdir_suffix, self.geominfo)
            self.pix_lib_phas = phas.pix_lib_phas(self.libdir, 3, (self.geom_lib.npix(),))
            noise_info['libdir'] = DNaV # self.libdir
            noise_info['spin'] = 2
        else:
            if noise_info.get('fns', DNaV) == DNaV:
                assert 0, "must provide fns"
            assert 'spin' in noise_info, "must provide spin"
            assert self.noise_weight is None, "rhits only applies to generated noise, not to external noise maps"
            noise_info.setdefault('libdir', opj(noise_info['libdir'], noise_info['fns']))
        self.noise_info = noise_info

        self.cacher = cachers.cacher_mem(safe=True)

    def _load_noise_weight(self, rhits):
        """1/sqrt(rhits) on the noise geometry, 0 where rhits = 0; None for uniform noise"""
        if rhits is None or (isinstance(rhits, int) and rhits == DNaV):
            return None
        if isinstance(rhits, str):
            r = np.load(rhits) if rhits.endswith('.npy') else hp.read_map(rhits)
        else:
            r = np.asarray(rhits, dtype=float)
        r = np.asarray(r, dtype=float)
        if self.geominfo[0] == 'healpix' and r.size != self.geom_lib.npix():
            r = hp.ud_grade(r, self.geominfo[1]['nside'])
        assert r.size == self.geom_lib.npix(), f"rhits has {r.size} pixels, noise geometry {self.geom_lib.npix()}"
        assert r.min() >= 0 and np.isclose(r.max(), 1.), "rhits must be relative hits with max 1 (same convention as NoiseModel)"
        return np.where(r > 0, 1. / np.sqrt(np.where(r > 0, r, 1.)), 0.)

    def get_sim_noise(self, idx, space, field, spin=2):
        if space == 'alm' and spin == 2:
            assert 0, "I don't think you want qlms ulms."
        if field == 'temperature' and spin == 2:
            assert 0, "I don't think you want spin-2 temperature."
        if field == 'temperature' and 'T' not in self.noise_info['nlev']:
            assert 0, "need to provide T key in nlev"
        if field == 'polarization' and 'P' not in self.noise_info['nlev']:
            assert 0, "need to provide P key in nlev"
        fn = 'noise_space{}_spin{}_field{}_{}'.format(space, spin, field, idx)
        if not self.cacher.is_cached(fn):
            if self.noise_info['libdir'] == DNaV:
                if self.geominfo[0] == 'healpix':
                    vamin = np.sqrt(hp.nside2pixarea(self.geominfo[1]['nside'], degrees=True)) * 60
                else:
                    ## FIXME this is a rough estimate, based on total sky coverage / npix()
                    vamin =  np.sqrt(4*np.pi) * (180/np.pi) / self.geom_lib.npix() * 60
                w = 1. if self.noise_weight is None else self.noise_weight   # NOTE inhomogeneous depth in pixel space, before any transform
                if field == 'polarization':
                    noise1 = self.noise_info['nlev']['P'] / vamin * self.pix_lib_phas.get_sim(int(idx), idf=1) * w
                    noise2 = self.noise_info['nlev']['P'] / vamin * self.pix_lib_phas.get_sim(int(idx), idf=2) * w
                    noise = np.array([noise1, noise2])
                    if space == 'map':
                        if spin == 0:
                            alm_buffer = self.geom_lib.map2alm_spin(noise, spin=2, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                            noise1 = self.geom_lib.alm2map(alm_buffer[0], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                            noise2 = self.geom_lib.alm2map(alm_buffer[1], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                            noise = np.array([noise1, noise2])
                    elif space == 'alm':
                        noise = self.geom_lib.map2alm_spin(noise, spin=2, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                elif field == 'temperature':
                    noise = self.noise_info['nlev']['T'] / vamin * self.pix_lib_phas.get_sim(int(idx), idf=0) * w
                    if space == 'alm':
                        noise = self.geom_lib.map2alm(noise, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
            else:
                # FIXME similar to get_sim_obs, catch multiple maps in same .fits
                if field == 'polarization':
                    if self.noise_info['spin'] == 2:
                        noise1 = load_file_wsec(opj(self.noise_info['libdir'], self.noise_info['fns']['Q'].format(idx)))
                        noise2 = load_file_wsec(opj(self.noise_info['libdir'], self.noise_info['fns']['U'].format(idx)))
                    elif self.noise_info['spin'] == 0:
                        noise1 = load_file_wsec(opj(self.noise_info['libdir'], self.noise_info['fns']['E'].format(idx)))
                        noise2 = load_file_wsec(opj(self.noise_info['libdir'], self.noise_info['fns']['B'].format(idx)))
                    noise = np.array([noise1, noise2])
                    if self.noise_info['space'] == 'map':
                        if space == 'alm':
                            if self.noise_info['spin'] == 0:
                                noise1 = self.geom_lib.map2alm(noise[0], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                noise2 = self.geom_lib.map2alm(noise[1], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                noise = np.array([noise1, noise2])
                            elif self.noise_info['spin'] == 2:
                                noise = self.geom_lib.map2alm_spin(noise, spin=self.noise_info['spin'], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                        elif space == 'map':
                            if self.noise_info['spin'] != spin:
                                if self.noise_info['spin'] == 0:
                                    alm_buffer1 = self.geom_lib.map2alm(noise[0], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                    alm_buffer2 = self.geom_lib.map2alm(noise[1], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                    noise = self.geom_lib.alm2map_spin([alm_buffer1,alm_buffer2], lmax=self.noise_info['lm_max'][0], spin=spin, mmax=self.noise_info['lm_max'][1], nthreads=4)
                                elif self.noise_info['spin'] == 2:
                                    alm_buffer = self.geom_lib.map2alm_spin(noise, spin=self.noise_info['spin'], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                    noise1 = self.geom_lib.alm2map(alm_buffer[0], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                    noise2 = self.geom_lib.alm2map(alm_buffer[1], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                    noise = np.array([noise1, noise2])
                    elif self.noise_info['space'] == 'alm':
                        if space == 'map':
                            if spin == 0:
                                noise1 = self.geom_lib.map2alm(noise[0], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                noise2 = self.geom_lib.map2alm(noise[1], lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                                noise = np.array([noise1, noise2])
                            elif spin == 2:
                                noise = self.geom_lib.alm2map_spin(noise, spin=spin, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                elif field == 'temperature':
                    noise = np.array(load_file_wsec(opj(self.noise_info['libdir'], self.noise_info['fns']['T'].format(idx))))
                    if self.noise_info['space'] == 'map':
                        if space == 'alm':
                            noise = self.geom_lib.map2alm(noise, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
                    elif self.noise_info['space'] == 'alm':
                        if space == 'map':
                            noise = self.geom_lib.alm2map(noise, lmax=self.noise_info['lm_max'][0], mmax=self.noise_info['lm_max'][1], nthreads=4)
            self.cacher.cache(fn, noise)
        return self.cacher.load(fn)


IsoWhiteNoise = WhiteNoise   # NOTE old name, kept so existing imports keep working
class Cls:
    """class for accessing CAMB-like file for CMB power spectra, optionally a distinct file for the lensing field (grad and curl component), and birefringence
    """    
    def __init__(self, fid_info=DNaV, seccomp=DNaV):
        assert seccomp != DNaV, "need to provide seccomp"
        assert isinstance(fid_info, dict) and 'camb' in fid_info, "fid_info takes {'camb': <set>, <secondary>: {<comp*2>: <add-on file(s)>}}, see utility/fiducial_spectra.py"
        self.all_secondaries_components = {
            'lensing': ['pp', 'ww'],
            'birefringence': ['ff'],
        }
        sp = fiducial_spectra.load_spectra(fid_info)
        # NOTE same keys as before (tt ee bb te pp pt pe + secondary autos), so get_fidCMB / get_fidsec are unchanged
        self.Cl_dict = dict(sp['unl'])
        for sec, cls in sp['sec'].items():
            for k, cl in cls.items():
                assert k not in self.Cl_dict or sec == 'lensing' and k in ('pp', 'pt', 'pe'), f"spectrum key '{k}' defined by two secondaries"
                self.Cl_dict[k] = cl
        self.files = sp['files']   # NOTE {relpath: sha8}, recorded in the sky data.info
        self.values = sp['values']
        self.Cl_dict_len = sp['len']
        self.fid_info = fid_info
        self.seccomp = seccomp

        self.cacher = cachers.cacher_mem(safe=True)


    def get_fidCMB(self, idx, component=['tt', 'ee', 'bb', 'te'], lmax=None):
        component = [component] if isinstance(component, str) else component
        fn = f"clcmb_{component}_{idx}"
        if not self.cacher.is_cached(fn):
            Cls = np.array([self.Cl_dict[key][:lmax+1] for key in component]) if lmax is not None else np.array([self.Cl_dict[key] for key in component])
            self.cacher.cache(fn, Cls)
        return self.cacher.load(fn)   
    

    def get_fidsec(self, idx, secondary=None, component=None, lmax=None, return_nonrec=False):
        # NOTE if return_nonrec is False, this function returns the fiducial spectra that are used for reconstruction
        # (i.e. whatever is in self.seccomp - or self.sec_info via the config file),
        # otherwise it returns all the spectra defined in self.all_secondaries_components
        if secondary is None:
            _ = self.seccomp.keys() if not return_nonrec else self.all_secondaries_components.keys()
            c_ = lambda x: self.seccomp[x] if not return_nonrec else self.all_secondaries_components[x]
            assert component is None, "don't provide component without secondary"
            return [self.get_fidsec(idx, sec, c_(sec), lmax, return_nonrec) for sec in _]
        if component is None:
            _ = self.seccomp[secondary] if not return_nonrec else self.all_secondaries_components[secondary]
            return np.array([self.get_fidsec(idx, secondary, comp, lmax, return_nonrec).squeeze() for comp in _])
        if isinstance(component, list):
            _ = self.seccomp[secondary] if not return_nonrec else self.all_secondaries_components[secondary]
            assert all(len(comp)==2 for comp in component), 'each component in the list must have length 2 (pp, ww, etc..), not {}'.format(component)
            if not return_nonrec: assert all([comp in _ for comp in component]), 'component not in secondary'
            return np.array([self.get_fidsec(idx, secondary, comp, lmax, return_nonrec).squeeze() for comp in component])
        if isinstance(secondary, list):
            c_ = lambda x: self.seccomp[x] if not return_nonrec else self.all_secondaries_components[x]
            return np.array([self.get_fidsec(idx, sec, [comp for comp in c_(sec) if comp in component], lmax, return_nonrec).squeeze() for sec in secondary])
        if not return_nonrec: assert component in self.all_secondaries_components[secondary], f'component {component} not in secondary {secondary}: {self.all_secondaries_components[secondary]}'
        fn = f"clssec{secondary}_{component}_{idx}"
        if not self.cacher.is_cached(fn):
            Cls = self.Cl_dict[component][:lmax+1] if lmax is not None else self.Cl_dict[component]
            self.cacher.cache(fn, np.array(Cls))
        return self.cacher.load(fn)
    

class Xpri:
    """class for generating primary CMB, and secondary realizations from power spectra
    """    
    def __init__(self, cls_lib=DNaV, geominfo=DNaV, CMB_info=DNaV, sec_info=DNaV):
        self.CMB_info = CMB_info
        self.sec_info = sec_info
        self.all_secondaries_components = {
            'lensing': ['p', 'w'],
            'birefringence': ['f'],
        }

        self.geominfo = geominfo
        if geominfo == DNaV:
            self.geominfo = ('healpix', {'nside':2048})
        self.geom_lib = get_geom(self.geominfo)

        if CMB_info.get('libdir', DNaV) == DNaV or (CMB_info.get('fn', DNaV) == DNaV and any(value['fn'] == DNaV for value in sec_info.values())):
            if cls_lib == DNaV:
                sec_info = {key: {'fns':DNaV, 'component':value['component'], 'libdir': DNaV, 'scale': 'p'} for key, value in sec_info.items()}
                self.cls_lib = Cls(CMB_info=DNaV, sec_info=copy.copy(sec_info)) # NOTE I pick all CMB component anyway
            else:
                self.cls_lib = cls_lib
        else:
            if ('libdir' in CMB_info and CMB_info['libdir'] != DNaV):
                for key, value in CMB_info.items():
                    if value == DNaV:
                        assert 0, f'need to provide {key}'
            else:
                for key in ['space', 'scale', 'modifier', 'lm_max', 'fns', 'component']:
                    if any(value['space'] == DNaV for value in sec_info.values()):
                        assert 0, 'need to provide {key} for all secondaries'

        self.CMB_info.setdefault('spin', 0 if CMB_info['space'] == 'alm' else 2) # TODO not hundred percent sure about this
        self.CMB_info.setdefault('libdir', DNaV)
        for sec in self.sec_info.keys():
            self.sec_info[sec].setdefault('libdir', DNaV)
            self.sec_info[sec].setdefault('modifier', lambda x: x)
        self.cacher = cachers.cacher_mem(safe=True)



    def get_sim_pri(self, idx, space, field, spin=2):
        """returns an priensed simulation field (temp,pol) in space (map, alm) and as spin (0,2). Note, spin is only applicable for pol, and returns QU for spin=2, and EB for spin=0.

        Args:
            idx (_type_): _description_
            space (_type_): _description_
            field (_type_): _description_
            spin (int, optional): _description_. Defaults to 2.

        Returns:
            _type_: _description_
        """
        
        if space == 'alm' and spin == 2:
            assert 0, "I don't think you want qlms ulms."
        if field == 'temperature' and spin == 2:
            assert 0, "I don't think you want spin-2 temperature."
        fn = f"primordial_space{space}_spin{spin}_field{field}_{idx}"
        if not self.cacher.is_cached(fn):
            if self.CMB_info['libdir'] == DNaV:
                Cls = self.cls_lib.get_fidCMB(idx, lmax=self.CMB_info['lm_max'][0])
                pri = np.array(self.cl2alm(Cls, field=field, seed=idx))
                if space == 'map':
                    if field == 'polarization':
                        if spin == 2:
                            pri = self.geom_lib.alm2map_spin(pri, lmax=self.CMB_info['lm_max'][0], spin=spin, mmax=self.CMB_info['lm_max'][1], nthreads=4)
                        elif spin == 0:
                            pri1 = self.geom_lib.alm2map(pri[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                            pri2 = self.geom_lib.alm2map(pri[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                            pri = np.array([pri1, pri2])
                    elif field == 'temperature':
                        pri = self.geom_lib.alm2map(pri, lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
            else:
                # FIXME similar to get_sim_obs, catch multiple maps in same .fits
                if field  == 'polarization':
                    if self.CMB_info['spin'] == 2:
                        pri1 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['Q'].format(idx)))
                        pri2 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['U'].format(idx)))
                    elif self.CMB_info['spin'] == 0:
                        pri1 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['E'].format(idx)))
                        pri2 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['B'].format(idx)))
                    pri =  np.array([pri1, pri2])
                    if self.CMB_info['space'] == 'map':
                        if space == 'alm':
                            if self.CMB_info['spin'] == 2:
                                pri = self.geom_lib.map2alm_spin(pri, spin=self.CMB_info['spin'], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                            elif self.CMB_info['spin'] == 0:
                                pri1 = self.geom_lib.map2alm(pri[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                pri2 = self.geom_lib.map2alm(pri[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                pri = np.array([pri1, pri2])
                        elif space == 'map':
                            if self.CMB_info['spin'] != spin:
                                if self.CMB_info['spin'] == 0:
                                    alm_buffer1 = self.geom_lib.map2alm(pri[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    alm_buffer2 = self.geom_lib.map2alm(pri[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    pri = self.geom_lib.alm2map_spin([alm_buffer1,alm_buffer2], lmax=self.CMB_info['lm_max'][0], spin=spin, mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                elif self.CMB_info['spin'] == 2:
                                    alm_buffer = self.geom_lib.map2alm_spin(pri, spin=self.CMB_info['spin'], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    pri1 = self.geom_lib.alm2map(alm_buffer[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    pri2 = self.geom_lib.alm2map(alm_buffer[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    pri = np.array([pri1, pri2])
                    elif self.CMB_info['space'] == 'alm':
                        if space == 'map':
                            if spin == 0:
                                pri = self.geom_lib.alm2map(pri, lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                            elif spin == 2:
                                pri = self.geom_lib.alm2map_spin(pri, spin=spin, lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                elif field == 'temperature':
                    pri = np.array(load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['T'].format(idx))))
                    if self.CMB_info['space'] == 'map':
                        if space == 'alm':
                            pri = self.geom_lib.map2alm(pri, lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                    elif self.CMB_info['space'] == 'alm':
                        if space == 'map':
                            pri = self.geom_lib.alm2map(pri, lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
            self.cacher.cache(fn, pri)
        return self.cacher.load(fn)
    

    def get_sim_sec(self, idx, space, secondary=None, component=None, return_nonrec=False):
        """ returns a secondary (phi, bf) in space (map, alm) and as component (grad, curl, if applicable). If secondary or component is None, it returns all, respectively.
        Args:
            idx (_type_): _description_
            space (_type_): _description_

        Returns:
            _type_: _description_
        """
        _ = self.sec_info.keys() if (not return_nonrec and not secondary==None) else self.all_secondaries_components.keys()
        c_ = lambda x: self.sec_info[x]['component'] if not return_nonrec else self.all_secondaries_components[x]
        if secondary is None:
            return [self.get_sim_sec(idx, space, sec, component=c_(sec), return_nonrec=return_nonrec) for sec in _]
            # seclist_sorted = sorted(self.sec_info.keys(), key=lambda x: template_index_secondaries.get(x, ''))
            # return [self.get_sim_sec(idx, space, key, component=component, return_nonrec=return_nonrec) for key in seclist_sorted]
        if secondary not in _:
            log.info(f"secondary {secondary} not available")
            return np.array([[]])
        if isinstance(component, str) and component not in c_(secondary):
            log.info(f"component {component} of {secondary} not available")
            return np.array([[]])
        if component is None:
            return np.array(self.get_sim_sec(idx, space, secondary, component=c_(secondary)))
            # return np.array([self.get_sim_sec(idx, space, secondary, component=comp, return_nonrec=return_nonrec) for comp in self.sec_info[secondary]['component']])
        if isinstance(component, (list, np.ndarray)):
            for comp in component:
                if comp not in c_(secondary):
                    log.info(f"component {comp} not available, removing from list")
                    component.remove(comp)
            return np.array([self.get_sim_sec(idx, space, secondary, component=comp, return_nonrec=return_nonrec) for comp in component])
        
        fn = f"{secondary}{component}_space{space}_{idx}"
        if not self.cacher.is_cached(fn):
            if secondary in self.sec_info and (self.sec_info[secondary]['libdir'] == DNaV or not component in self.sec_info[secondary]['component']):
                log.info(f'generating {secondary} {component} from cl')
                Clpf = self.cls_lib.get_fidsec(idx, secondary, component*2, return_nonrec=return_nonrec).squeeze()
                Clpf = Clpf * self.sec_info[secondary].get('cl_modifier_factor', 1.0)
                Clp = self.clsecsf2clsecp(secondary, Clpf)
                sec = self.clp2seclm(secondary, component, Clp, idx)
                if secondary == 'birefringence' and component == 'f':   # NOTE isotropic angle alpha0: a fixed monopole, the same in every sim
                    sec[0] += np.sqrt(4 * np.pi) * self.cls_lib.values.get('birefringence', {}).get('alpha0', 0.)
                ## NOTE secondaries are always stored "raw". Modification happens post-loading and post-generation.
                # sec = self.sec_info[secondary]['modifier'](sec)
                if space == 'map':
                    sec = self.geom_lib.alm2map(sec, lmax=self.sec_info[secondary]['LM_max'][0], mmax=self.sec_info[secondary]['LM_max'][1], nthreads=4)
            elif secondary not in self.sec_info:
                log.info(f'generating {secondary} {component} from cl')
                Clpf = self.cls_lib.get_fidsec(idx, secondary, component*2, return_nonrec=return_nonrec).squeeze()
                Clp = self.clsecsf2clsecp(secondary, Clpf)
                sec = self.clp2seclm(secondary, component, Clp, idx)
                ## If it comes from CL, like Gauss secs, then sec modification must happen here
                if secondary in self.sec_info: sec = self.sec_info[secondary]['modifier'](sec)
                if space == 'map':
                    sec = self.geom_lib.alm2map(sec, lmax=self.sec_info[secondary]['LM_max'][0], mmax=self.sec_info[secondary]['LM_max'][1], nthreads=4)
            else:
                ## Existing sec is loaded, this e.g. is a kappa map on disk
                if self.sec_info[secondary]['space'] == 'map':
                    sec = np.array(load_file_wsec(opj(self.sec_info[secondary]['libdir'], self.sec_info[secondary]['fn'][component].format(idx))), dtype=float)
                else:
                    sec = np.array(load_file_wsec(opj(self.sec_info[secondary]['libdir'], self.sec_info[secondary]['fn'][component].format(idx))), dtype=complex)
                if self.sec_info[secondary]['space'] == 'map':
                    self.geominfo_sec = ('healpix', {'nside':hp.npix2nside(sec.shape[0])})
                    self.geomlib_sec = get_geom(self.geominfo_sec)
                    sec = self.geomlib_sec.map2alm(sec, lmax=self.sec_info[secondary]['LM_max'][0], mmax=self.sec_info[secondary]['LM_max'][1], nthreads=4)
                ## sec modifcation
                sec = self.sec_info[secondary]['modifier'](sec)
                sec = self.pflm2plm(secondary, sec)
                if space == 'map':
                    sec = self.geom_lib.alm2map(sec, lmax=self.sec_info[secondary]['LM_max'][0], mmax=self.sec_info[secondary]['LM_max'][1], nthreads=4)
            self.cacher.cache(fn, sec)
        return self.cacher.load(fn)
    

    def pflm2plm(self, secondary, seclm):
        return seclm
    # FIXME scale is not implemented yet, proceeding code would not know how to handle it
        # NOTE naming convention is sec, but it can be grad or curl
        if self.sec_info[secondary]['scale'] == 'c':
            return klm2plm(seclm, self.sec_info[secondary]['LM_max'][0])
        elif self.sec_info[secondary]['scale'] == 'd':
            return dlm2plm(seclm, self.sec_info[secondary]['LM_max'][0])
        elif self.sec_info[secondary]['scale'] == 'p':
            return seclm


    def clsecsf2clsecp(self, secondary, cl):
        return cl
        # FIXME scale is not implemented yet, proceeding code would not know how to handle it
        if self.sec_info[secondary]['scale'] == 'c':
            return clk2clp(cl, self.sec_info[secondary]['LM_max'][0])
        elif self.sec_info[secondary]['scale'] == 'd':
            return cld2clp(cl, self.sec_info[secondary]['LM_max'][0])
        elif self.sec_info[secondary]['scale'] == 'p':
            return cl
        else:
            assert 0, f"scale not recognized: {self.sec_info[secondary]['scale']}"


    def cl2alm(self, cls, field, seed):
        np.random.seed(int(seed))
        alms = hp.synalm(cls, self.CMB_info['lm_max'][0], new=True)
        if field == 'polarization':
            return alms[1:]
        elif field == 'temperature':
            return alms[0]
    

    def clp2seclm(self, secondary, component, clp, seed, return_nonrec=False):
        combined_str = f"{secondary}_{component}_{seed}".encode()
        hashed_seed = int(hashlib.sha256(combined_str).hexdigest(), 16) % (2**32)  # Convert to 32-bit int
        np.random.seed(hashed_seed)
        if secondary not in self.sec_info:
            LM_max = list(self.sec_info.values())[0]['LM_max']
        else:
            LM_max = self.sec_info[secondary]['LM_max']
        sec = hp.synalm(clp, LM_max[0])
        return sec


class Xsky:
    """class for generating lensed CMB and phi realizations from priensed realizations, using lenspyx for the lensing operation
    """    
    def __init__(self, pri_lib=DNaV, geominfo=DNaV, CMB_info=DNaV, operator_info=DNaV, fixed_secondary_seed=None, operator_order=DNaV, gaussianized_sims=DNaV, cls_len=DNaV):
        self.gaussianized_sims = gaussianized_sims
        self.Cl_dict_len = cls_len   # NOTE lensed spectra of the sim truth's CAMB set

        self.geominfo = geominfo
        if geominfo == DNaV:
            self.geominfo = ('healpix', {'nside':2048})
        self.geom_lib = get_geom(self.geominfo)

        if CMB_info.get('libdir', DNaV) == DNaV: # NOTE needs being generated
            if pri_lib != DNaV:
                self.pri_lib = pri_lib
            else:
                assert 0, 'need to provide pri_lib'
        else:
            check_dict(CMB_info)
        self.CMB_info = CMB_info
        self.lm_max_sky = CMB_info.get('lm_max_sky', CMB_info['lm_max'])

        self.operator_info = operator_info
        # NOTE this just sorts the operators according to operator_order, which is a delensalot config parameter
        self.operators = [self.get_operator(key, op) for key, op in 
                          (sorted(operator_info.items(), key=lambda kv: operator_order.index(kv[0])) if operator_order is not DNaV else operator_info.items())
                          ]
        self.cacher = cachers.cacher_mem(safe=True)

        self.CMB_info.setdefault('spin', 0 if CMB_info['space'] == 'alm' else 2) # TODO not hundred percent sure about this
        self.CMB_info.setdefault('libdir', DNaV)

        self.fixed_secondary_seed = fixed_secondary_seed


    def get_operator(self, opk, opv):
        if opk == 'birefringence':
            return operator_secondary.birefringence(opv)
        elif opk == 'lensing':
            return operator_secondary.lensing(opv)


    def get_sim_sky(self, idx, space, field, spin=2):
        """returns a lensed simulation field (temperature, polarization) in space (map, alm) and as spin (0,2). Note, spin is only applicable for pol, and returns QU for spin=2, and EB for spin=0.

        Args:
            idx (_type_): _description_
            space (_type_): _description_
            field (_type_): _description_
            spin (int, optional): _description_. Defaults to 2.

        Returns:
            _type_: _description_
        """
        if space == 'alm' and spin == 2:
            assert 0, "I don't think you want qlms ulms."
        if field == 'temperature' and spin == 2:
            assert 0, "I don't think you want spin-2 temperature."

        secondary_seed = idx if self.fixed_secondary_seed is None else self.fixed_secondary_seed
        # NOTE Logic as follows: there is a cacher and a disk. If something is already in cache, no need to load it from disk. If spin X is requested but spin Y is stored, reuse, just convert. If none of it, generate
        fn = f"sky_space{space}_spin{spin}_field{field}_{idx}"
        log.debug(f"requesting{fn}")
        self.lenjob_geomlib = next(op.geomlib for op in self.operators if op.ID == 'lensing')
        if not self.cacher.is_cached(fn):
            if self.gaussianized_sims == 'unl':
                # ============================================================
                # GAUSSIANIZED UNL SIMULATION BRANCH
                # ============================================================
                sky = self.pri_lib.get_sim_pri(idx, space=space, field=field, spin=spin)
                self.cacher.cache(fn, np.array(sky))
                return self.cacher.load(fn)
            if (self.gaussianized_sims == True) or (self.gaussianized_sims == "len"):
                # ============================================================
                # GAUSSIANIZED LEN SIMULATION BRANCH
                # ============================================================
                sky = self.get_Gaussianized_sims(idx, space, field, spin)
                return self.cacher.load(fn)
            fn_other = f"sky_space{space}_spin{self.CMB_info['spin']}_field{field}_{idx}"
            if not self.cacher.is_cached(fn_other):
                log.debug('..nothing cached..')
                if self.CMB_info['libdir'] == DNaV:
                    log.debug('.., generating.')
                    pri = self.pri_lib.get_sim_pri(idx, space='alm', field=field, spin=0)
                    for operator in self.operators:
                        sec = self.pri_lib.get_sim_sec(secondary_seed, space='alm', secondary=operator.ID)
                        if operator.ID == 'lensing': 
                            sec = np.array([alm_copy(s, None, operator.LM_max[0], operator.LM_max[1]) for s in sec], dtype=complex)
                            h2d = np.sqrt(np.arange(operator.LM_max[0] + 1) * np.arange(1, operator.LM_max[0] + 2))
                            [almxfl(s, h2d, operator.LM_max[1], True) for s in sec]
                            operator.set_field(sec)
                            pri = operator.act(pri, spin=2 if field == 'polarization' else 0)
                        elif operator.ID == 'birefringence':
                            if field != 'temperature':
                                sec = np.array([alm_copy(s, None, *operator.LM_max) for s in sec], dtype=complex)
                                operator.set_field(sec)
                                pri = operator.act(pri, spin=2 if field == 'polarization' else 0)
                    sky = pri
                    if field == 'polarization':
                        # NOTE the lensed alms live at the draw band; truncate to the sky band
                        # before any transform, or the declared lmax will not match the array
                        # size and the alm indexing is silently scrambled.
                        sky = np.array([alm_copy(s, None, *self.lm_max_sky)
                                        for s in np.atleast_2d(sky)], dtype=complex)
                        sky = self.lenjob_geomlib.alm2map_spin(sky, lmax=self.lm_max_sky[0], spin=2, mmax=self.lm_max_sky[1], nthreads=4)
                        if space == 'map':
                            if spin == 0:
                                alm_buffer = self.lenjob_geomlib.map2alm_spin(sky, spin=2, lmax=self.lm_max_sky[0], mmax=self.lm_max_sky[1], nthreads=4)
                                sky1 = self.geom_lib.alm2map(alm_buffer[0], lmax=self.lm_max_sky[0], mmax=self.lm_max_sky[1], nthreads=4)
                                sky2 = self.geom_lib.alm2map(alm_buffer[1], lmax=self.lm_max_sky[0], mmax=self.lm_max_sky[1], nthreads=4)
                                sky = np.array([sky1, sky2])
                            elif spin == 2:
                                sky = self.lenjob_geomlib.map2alm_spin(copy.copy(sky), spin=2, lmax=self.lm_max_sky[0], mmax=self.lm_max_sky[1], nthreads=4)
                                sky = self.geom_lib.alm2map_spin(copy.copy(sky), lmax=self.lm_max_sky[0], spin=2, mmax=self.lm_max_sky[1], nthreads=4)
                        elif space == 'alm':
                            sky = self.lenjob_geomlib.map2alm_spin(sky, lmax=self.lm_max_sky[0], spin=2, mmax=self.lm_max_sky[1], nthreads=4)
                    elif field == 'temperature':
                        sky = alm_copy(np.atleast_1d(sky).squeeze(), None, *self.lm_max_sky)
                        sky = self.lenjob_geomlib.alm2map(sky, lmax=self.lm_max_sky[0], mmax=self.lm_max_sky[1], nthreads=4)
                        if space == 'map':
                            sky = self.lenjob_geomlib.map2alm(copy.copy(sky), lmax=self.lm_max_sky[0], mmax=self.lm_max_sky[1], nthreads=4)
                            sky = self.geom_lib.alm2map(copy.copy(sky), lmax=self.lm_max_sky[0], mmax=self.lm_max_sky[1], nthreads=4)
                        elif space == 'alm':
                            sky = self.lenjob_geomlib.map2alm(sky, lmax=self.lm_max_sky[0], mmax=self.lm_max_sky[1], nthreads=4)
                else:
                    log.debug('.., but stored on disk.')
                    # FIXME similar to get_sim_obs, catch multiple maps in same .fits
                    if field == 'polarization':
                        if self.CMB_info['spin'] == 2:
                            sky1 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['Q'].format(idx)))
                            sky2 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['U'].format(idx)))
                        elif self.CMB_info['spin'] == 0:
                            sky1 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['E'].format(idx)))
                            sky2 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['B'].format(idx)))
                        sky = np.array([sky1, sky2])
                        if self.CMB_info['space'] == 'map':
                            if space == 'alm':
                                if self.CMB_info['spin'] == 0:
                                    sky1 = self.geom_lib.map2alm(sky[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    sky2 = self.geom_lib.map2alm(sky[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    sky = np.array([sky1, sky2])
                                else:
                                    sky = self.geom_lib.map2alm_spin(sky, spin=self.CMB_info['spin'], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                            elif space == 'map':
                                if self.CMB_info['spin'] != spin:
                                    if self.CMB_info['spin'] == 0:
                                        alm_buffer1 = self.geom_lib.map2alm(sky[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                        alm_buffer2 = self.geom_lib.map2alm(sky[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                        sky = self.geom_lib.alm2map_spin([alm_buffer1,alm_buffer2], lmax=self.CMB_info['lm_max'][0], spin=spin, mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    elif self.CMB_info['spin'] == 2:
                                        alm_buffer = self.geom_lib.map2alm_spin(sky, spin=self.CMB_info['spin'], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                        sky1 = self.geom_lib.alm2map(alm_buffer[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                        sky2 = self.geom_lib.alm2map(alm_buffer[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                        sky = np.array([sky1, sky2])
                        elif self.CMB_info['space'] == 'alm':
                            if space == 'map':
                                if spin == 0:
                                    sky1 = self.geom_lib.alm2map(sky[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    sky2 = self.geom_lib.alm2map(sky[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    sky = np.array([sky1, sky2])
                                else:
                                    sky = self.geom_lib.alm2map_spin(sky, spin=spin, lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                    elif field == 'temperature':
                        sky = np.array(load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['T'].format(idx))))
                        if self.CMB_info['space'] == 'map':
                            if space == 'alm':
                                sky = self.geom_lib.map2alm(sky, lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                        elif self.CMB_info['space'] == 'alm':
                            if space == 'map':
                                sky = self.geom_lib.alm2map(sky, lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
            else:
                log.debug('found "{}"'.format(fn_other))
                sky = self.cacher.load(fn_other)
                if space == 'map':
                    sky = self.geom_lib.alm2map_spin(self.lenjob_geomlib.map2alm_spin(sky, spin=self.CMB_info['spin'], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4), lmax=self.CMB_info['lm_max'][0], spin=spin, mmax=self.CMB_info['lm_max'][1], nthreads=4)
            self.cacher.cache(fn, np.array(sky))
        return self.cacher.load(fn)

    def get_Gaussianized_sims(self, idx, space, field, spin=2):
        fn = f"sky_space{space}_spin{spin}_field{field}_{idx}"
        log.debug(".. generating gaussianized lensed CMB realization")

        lmax = self.CMB_info['lm_max'][0]

        # ---- draw alms from lensed spectra ----
        if field == 'temperature':
            cls = self.Cl_dict_len['tt']
            alm = hp.synalm(cls, lmax, new=True)

        elif field == 'polarization':
            # expect TT, EE, BB, TE in Cl_dict_len
            cls = (
                self.Cl_dict_len['tt'],
                self.Cl_dict_len['ee'],
                self.Cl_dict_len['bb'],
                self.Cl_dict_len['te'],
            )
            alms = hp.synalm(cls, lmax, new=True)
            # alms order: T, E, B
            alm = alms[1:]  # return E,B for pol

        else:
            raise ValueError(field)

        # ---- convert to requested space / spin ----
        if field == 'temperature':
            if space == 'map':
                sky = self.geom_lib.alm2map(alm, lmax=lmax, mmax=self.CMB_info['lm_max'][1], nthreads=4)
            else:
                sky = alm

        elif field == 'polarization':
            if space == 'alm':
                sky = alm
            elif space == 'map':

                if spin == 2:
                    sky = self.geom_lib.alm2map_spin(
                        alm,
                        spin=2,
                        lmax=lmax,
                        mmax=self.CMB_info['lm_max'][1],
                        nthreads=4
                    )

                elif spin == 0:
                    sky1 = self.geom_lib.alm2map(
                        alm[0],
                        lmax=lmax,
                        mmax=self.CMB_info['lm_max'][1],
                        nthreads=4
                    )
                    sky2 = self.geom_lib.alm2map(
                        alm[1],
                        lmax=lmax,
                        mmax=self.CMB_info['lm_max'][1],
                        nthreads=4
                    )
                    sky = np.array([sky1, sky2])
        self.cacher.cache(fn, np.array(sky))
        return sky


class Xobs:
    """class for generating/handling observed CMB realizations from sky maps together with a noise realization and transfer function to mimick an experiment
    """
    def __init__(self, maps=DNaV, sky_lib=DNaV, geominfo=DNaV, CMB_info=DNaV, obs_info=DNaV):
        self.CMB_info = CMB_info
        self.lm_max_sky = CMB_info.get('lm_max_sky', CMB_info['lm_max'])
        self.obs_info = obs_info
        
        self.geominfo = geominfo
        if geominfo == DNaV:
            self.geominfo = ('healpix', {'nside':2048})
        self.geom_lib = get_geom(self.geominfo)
         
        self.noise_lib = obs_info['noise_info']['noise_lib'] if obs_info != DNaV else DNaV
        
        self.maps = maps
        if np.all(self.maps != DNaV):
            fn = f"obs_space{CMB_info['space']}_spin{CMB_info['spin']}_field{CMB_info['field']}_0"
            self.cacher.cache(fn, np.array(self.maps))
        else:
            if CMB_info.get('libdir', DNaV) == DNaV:
                if sky_lib == DNaV:
                    assert 0, 'need to provide sky_lib'
                else:
                    self.sky_lib = sky_lib
                if np.all(obs_info.get('transfunction', DNaV) == DNaV):
                    assert 0, 'need to give transfunction'     
            else:
                check_dict(CMB_info)
        self.CMB_info.setdefault('spin', 0 if CMB_info['space'] == 'alm' else 2) # TODO not hundred percent sure about this
        self.CMB_info.setdefault('libdir', DNaV)
        self.fullsky = True #FIXME make it dependent on userdata: if Xobs is set via simhandler, then check if user data is full sky or not.
        self.cacher = cachers.cacher_mem(safe=True)


    def get_sim_obs(self, idx, space, field, spin=2):
        """_summary_

        Args:
            idx (_type_): _description_
            space (_type_): _description_
            field (_type_): _description_
            spin (int, optional): _description_. Defaults to 2.

        Returns:
            _type_: _description_
        """
        # NOTE cached/generated obs data lives at the sky band. CMB_info['lm_max'] may be the
        # draw band (with lensing headroom), so conversions between cached spin/space
        # representations must use lm_max_sky. The on-disk branch below is left at
        # CMB_info['lm_max'], as that describes externally supplied data.
        lmax_sky, mmax_sky = self.lm_max_sky
        if space == 'alm' and spin == 2:
            assert 0, "I don't think you want qlms ulms."
        if field == 'temperature' and spin == 2:
            assert 0, "I don't think you want spin-2 temperature."
        if not self.fullsky:
            assert self.CMB_info['spin'] == spin, "can only provide existing data"
            assert self.CMB_info['space'] == space, "can only provide existing data"
        fn = f'obs_space{space}_spin{spin}_field{field}_{idx}'
        log.debug(f'requesting "{fn}"')
        fn_otherspin = f"obs_space{space}_spin{self.CMB_info['spin']}_field{field}_{idx}"
        fn_otherspace = ''
        fn_otherspacespin = ''
        if self.CMB_info['space'] == 'alm':
            fn_otherspace = f"obs_spacealm_spin0_field{field}_{idx}"
        elif self.CMB_info['space'] == 'map':
            fn_otherspace = f"obs_spacemap_spin{spin}_field{field}_{idx}"
        if self.CMB_info['space'] == "alm":
            fn_otherspacespin = f"obs_spacealm_spin0_field{field}_{idx}"
        elif self.CMB_info['space'] == 'map':
            fn_otherspacespin = f"obs_spacemap_spin{self.CMB_info['spin']}_field{field}_{idx}"

        if not self.cacher.is_cached(fn) and not self.cacher.is_cached(fn_otherspin) and not self.cacher.is_cached(fn_otherspacespin) and not self.cacher.is_cached(fn_otherspace):
            log.debug('..nothing cached..')
            if self.CMB_info['libdir'] == DNaV: # sky data comes from sky_lib, and we add noise
                log.debug('.., generating.')
                obs = self.sky2obs(
                    np.copy(self.sky_lib.get_sim_sky(idx, spin=spin, space=space, field=field)),
                    np.copy(self.noise_lib.get_sim_noise(idx, spin=spin, field=field, space=space)),
                    spin=spin,
                    space=space,
                    field=field)

            elif self.CMB_info['libdir'] != DNaV:  # observed data is somewhere
                log.debug('.., but stored on disk.')
                if field == 'polarization':
                    if self.CMB_info['spin'] == 2:
                        assert 'Q' in self.CMB_info['fns'], 'Q map not found - check config file'
                        assert 'U' in self.CMB_info['fns'], 'U map not found - check config file'
                        if self.CMB_info['fns']['Q'] == self.CMB_info['fns']['U'] and self.CMB_info['fns']['Q'].endswith('.fits'):
                            # Assume implicitly that Q is field=1, U is field=2
                            obs1 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['Q'].format(idx)), ifield=1)
                            obs2 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['U'].format(idx)), ifield=2)
                        else:
                            obs1 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['Q'].format(idx)))
                            obs2 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['U'].format(idx)))
                    elif self.CMB_info['spin'] == 0:
                        assert 'E' in self.CMB_info['fns'], 'E map not found - check config file'
                        assert 'B' in self.CMB_info['fns'], 'B map not found - check config file'
                        if self.CMB_info['fns']['E'] == self.CMB_info['fns']['B'] and self.CMB_info['fns']['B'].endswith('.fits'):  
                            # Assume implicitly that E is field=1, B is field=2
                            obs1 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['E'].format(idx)), ifield=1)
                            obs2 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['B'].format(idx)), ifield=2)
                        else:
                            obs1 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['E'].format(idx)))
                            obs2 = load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['B'].format(idx)))

                    obs = np.array([obs1, obs2])
                    if self.CMB_info['space'] == 'map':
                        log.debug('data stored as map')
                        if space == 'map':
                            log.debug('i want map')
                            if self.CMB_info['spin'] != spin:
                                if self.CMB_info['spin'] == 0:
                                    log.debug(f"need to swap spin from {self.CMB_info['spin']} to {spin}")
                                    alm_buffer1 = self.geom_lib.map2alm(obs[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    alm_buffer2 = self.geom_lib.map2alm(obs[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    obs = self.geom_lib.alm2map_spin(np.copy([alm_buffer1,alm_buffer2]), lmax=self.CMB_info['lm_max'][0], spin=spin, mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                elif self.CMB_info['spin'] == 2:
                                    alm_buffer = self.geom_lib.map2alm_spin(obs, spin=self.CMB_info['spin'], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    obs1 = self.geom_lib.alm2map(alm_buffer[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    obs2 = self.geom_lib.alm2map(alm_buffer[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                    obs = np.array([obs1, obs2])
                            obs1 = self.CMB_info['modifier'](obs[0])
                            obs2 = self.CMB_info['modifier'](obs[1])
                            obs = np.array([obs1, obs2]) 
                            log.debug('done modifying')
                        elif space == 'alm':
                            obs1 = self.CMB_info['modifier'](obs[0])
                            obs2 = self.CMB_info['modifier'](obs[1])
                            obs = np.array([obs1, obs2]) 
                            if self.CMB_info['spin'] == 0:
                                obs1 = self.geom_lib.map2alm(obs[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                obs2 = self.geom_lib.map2alm(obs[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                obs = np.array([obs1, obs2])
                            else:
                                obs = self.geom_lib.map2alm_spin(obs, spin=self.CMB_info['spin'], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                    
                    elif self.CMB_info['space'] == 'alm':
                        log.debug('data stored as alm')
                        if space == 'map':
                            log.debug(f"want map, but data is stored as alm")
                            if spin == 0:
                                log.debug("i want spin 0")
                                obs1 = self.geom_lib.alm2map(obs[0], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                obs2 = self.geom_lib.alm2map(obs[1], lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                                obs = np.array([obs1, obs2])
                            else:
                                log.debug("i want spin 2")
                                obs = self.geom_lib.alm2map_spin(obs, lmax=self.CMB_info['lm_max'][0], spin=spin, mmax=self.CMB_info['lm_max'][1], nthreads=4)
                elif field == 'temperature':
                    assert 'T' in self.CMB_info['fns'], 'temperature map not found - check config file'
                    obs = np.array(load_file_wsec(opj(self.CMB_info['libdir'], self.CMB_info['fns']['T'].format(idx))))
                    if self.CMB_info['space'] == 'map':
                        if space == 'alm':
                            obs = self.geom_lib.map2alm(obs, lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                    elif self.CMB_info['space'] == 'alm':
                        if space == 'map':
                            obs = self.geom_lib.alm2map(obs, lmax=self.CMB_info['lm_max'][0], mmax=self.CMB_info['lm_max'][1], nthreads=4)
                    obs = self.CMB_info['modifier'](obs)
                self.cacher.cache(fn, obs)
            self.cacher.cache(fn, obs)
        elif self.cacher.is_cached(fn):
            log.debug('found "{}"'.format(fn))
            pass
        elif self.cacher.is_cached(fn_otherspin):
            log.debug('found "{}"'.format(fn_otherspin))
            obs = np.array(self.cacher.load(fn_otherspin))
            if space == 'map':
                if self.CMB_info['spin'] == 0:
                    obs1 = self.geom_lib.map2alm(obs[0], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
                    obs2 = self.geom_lib.map2alm(obs[1], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
                    obs = np.array([obs1, obs2])
                    obs = self.geom_lib.alm2map_spin(obs, lmax=lmax_sky, spin=2, mmax=mmax_sky, nthreads=4)
                else:
                    obs = self.geom_lib.map2alm_spin(obs, spin=self.CMB_info['spin'], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
                    obs1 = self.geom_lib.alm2map(obs[0], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
                    obs2 = self.geom_lib.alm2map(obs[1], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
                    obs = np.array([obs1, obs2])
            self.cacher.cache(fn, obs)
        elif self.cacher.is_cached(fn_otherspace):
            log.debug('found "{}"'.format(fn_otherspace))
            obs = np.array(self.cacher.load(fn_otherspace))
            if field == 'polarization':
                if self.CMB_info['space'] == 'alm':
                    if spin == 0:
                        obs1 = self.geom_lib.alm2map(obs[0], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
                        obs2 = self.geom_lib.alm2map(obs[1], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
                        obs = np.array([obs1, obs2])
                    elif spin == 2:
                        obs = self.geom_lib.alm2map_spin(obs, lmax=lmax_sky, spin=spin, mmax=mmax_sky, nthreads=4)
                elif self.CMB_info['space'] == 'map':
                    if self.CMB_info['spin'] == 0:
                        alm_buffer1 = self.geom_lib.map2alm(obs[0], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
                        alm_buffer2 = self.geom_lib.map2alm(obs[1], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
                        obs = np.array([alm_buffer1, alm_buffer2])
                    elif self.CMB_info['spin'] == 2:
                        obs = self.geom_lib.map2alm_spin(obs, spin=self.CMB_info['spin'], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
            elif field == 'temperature':
                if self.CMB_info['space'] == 'alm': 
                    obs = self.geom_lib.alm2map(obs, lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
                elif self.CMB_info['space'] == 'map':
                    obs = self.geom_lib.map2alm(obs, lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
            self.cacher.cache(fn, obs)
        elif self.cacher.is_cached(fn_otherspacespin):
            log.debug('found "{}"'.format(fn_otherspacespin))
            obs = np.array(self.cacher.load(fn_otherspacespin))
            if self.CMB_info['space'] == 'alm':
                obs = self.geom_lib.alm2map_spin(obs, lmax=lmax_sky, spin=spin, mmax=mmax_sky, nthreads=4)
            elif self.CMB_info['space'] == 'map':
                obs = self.geom_lib.map2alm_spin(obs, spin=self.CMB_info['spin'], lmax=lmax_sky, mmax=mmax_sky, nthreads=4)
            self.cacher.cache(fn, obs)
        return self.cacher.load(fn)


    def sky2obs(self, sky, noise, spin, space, field):
        lmax, mmax = self.lm_max_sky
        if field == 'polarization':
            if space == 'map':
                if spin == 0:
                    sky1 = self.geom_lib.map2alm(sky[0], lmax=lmax, mmax=mmax, nthreads=4)
                    sky2 = self.geom_lib.map2alm(sky[1], lmax=lmax, mmax=mmax, nthreads=4)
                    sky = np.array([sky1, sky2])
                elif spin == 2:
                    sky = self.geom_lib.map2alm_spin(sky, spin=spin, lmax=lmax, mmax=mmax, nthreads=4)
            hp.almxfl(sky[0], self.obs_info['transfunction'], inplace=True)
            hp.almxfl(sky[1], self.obs_info['transfunction'], inplace=True)
            if space == 'map':
                if spin == 0:
                    sky1 = self.geom_lib.alm2map(sky[0], lmax=lmax, mmax=mmax, nthreads=4)
                    sky2 = self.geom_lib.alm2map(sky[1], lmax=lmax, mmax=mmax, nthreads=4)
                    sky = np.array([sky1, sky2])
                elif spin == 2:
                    sky = np.array(self.geom_lib.alm2map_spin(sky, spin=spin, lmax=lmax, mmax=mmax, nthreads=4))
                return sky + noise
            else:
                return sky + noise
        elif field == 'temperature':
            if space == 'map':
                sky = self.geom_lib.map2alm(sky, lmax=lmax, mmax=mmax, nthreads=4)
            hp.almxfl(sky, self.obs_info['transfunction'], inplace=True)
            if space == 'map':
                return np.array(self.geom_lib.alm2map(sky, lmax=lmax, mmax=mmax, nthreads=4)) + noise
            else:
                return sky + noise


    def get_sim_noise(self, idx, space, field, spin=2):
        return self.noise_lib.get_sim_noise(idx, spin=spin, space=space, field=field)
  

class DataSource:
    """Entry point for data handling and generating simulations.
    Data can be cl, pri, len, or obs, .. and alms or maps. Simhandler connects the individual libraries and decides what can be generated.
    E.g.: If obs data provided, len data cannot be generated.
    """ 
    def __init__(self, flavour, libdir_suffix, sec_info, fixed_secondary_seed, maps=DNaV, geominfo=DNaV, fid_info=DNaV, CMB_info=DNaV, obs_info=DNaV, operator_info=DNaV, operator_order=DNaV, gaussianized_sims=DNaV):
        """Entry point for simulation data handling.
        Simhandler() connects the individual librariers together accordingly, depending on the provided data.
        It never stores data on disk itself, only in memory.

        Args:
            flavour (str): 'obs', 'sky', 'pri'
            maps (np.ndarray): CMB data in map space
            geominfo (tuple): geometry information
            CMB_info (dict): CMB information
            sec_info (dict): secondary CMB information
            obs_info (dict): observation information
            operator_info (dict): operator_info for secondaries
        """
        sec_info, CMB_info, obs_info, operator_info, fid_info = (copy.deepcopy(x) for x in (sec_info, CMB_info, obs_info, operator_info, fid_info))
        self.fixed_secondary_seed = fixed_secondary_seed
        seccomp = {sec : [comp*2 for comp in sec_info[sec]['component']] for sec in sec_info}

        self.libdir_suffix = libdir_suffix
        if CMB_info['space'] == 'alm':
            assert CMB_info['spin'] == 0, "spin has to be 0 for alm space"

        if flavour == 'obs':
            assert CMB_info['space'] in ['map','alm'], "obs CMB data can only be in map or alm space"
            if np.all(maps == DNaV):
                check_dict(CMB_info)
            else:
                for key in ['spin', 'lm_max', 'field']:
                    if CMB_info[key] == DNaV:
                        assert 0, 'need to provide {}'.format(key)
            self.cls_lib = Cls(fid_info=copy.deepcopy(fid_info), seccomp=seccomp)
            self.obs_lib = Xobs(maps=maps, geominfo=geominfo, CMB_info=copy.deepcopy(CMB_info))
        else:
            if flavour == 'sky':
                assert CMB_info['space'] in ['map','alm'], "sky CMB data can only be in map or alm space"
                assert not (contains_DNaV(obs_info)), "need to provide complete obs_info"
                self.cls_lib = Cls(fid_info=copy.deepcopy(fid_info), seccomp=seccomp)
                self.sky_lib = Xsky(pri_lib=DNaV, geominfo=geominfo, CMB_info=copy.deepcopy(CMB_info), operator_info=copy.deepcopy(operator_info), fixed_secondary_seed=fixed_secondary_seed, operator_order=operator_order, gaussianized_sims=gaussianized_sims, cls_len=self.cls_lib.Cl_dict_len)
                
                self.libdir = self.sky_lib.CMB_info['libdir']
                self.fns = self.sky_lib.CMB_info['fns']
            elif flavour == 'pri':
                if any([sec['space'] != 'cl' for sec in sec_info.values()]):
                    assert not (contains_DNaV(sec_info, ignore_keys={'libdir', 'fn','scale'})), f"need to provide complete sec_info, {sec_info}"
                assert not (contains_DNaV(obs_info, ignore_keys={'libdir', 'fns'})), f"need to provide complete obs_info, {obs_info}"
                self.cls_lib = Cls(fid_info=copy.deepcopy(fid_info), seccomp=seccomp)

                self.pri_lib = Xpri(cls_lib=self.cls_lib, geominfo=geominfo, CMB_info=copy.deepcopy(CMB_info), sec_info=copy.deepcopy(sec_info))
                self.sky_lib = Xsky(pri_lib=self.pri_lib, geominfo=geominfo, CMB_info=copy.deepcopy(CMB_info), operator_info=copy.deepcopy(operator_info), fixed_secondary_seed=fixed_secondary_seed, operator_order=operator_order, gaussianized_sims=gaussianized_sims, cls_len=self.cls_lib.Cl_dict_len)

            if obs_info['noise_info'].get('libdir', DNaV) == DNaV:
                noise_lib = WhiteNoise(geominfo=geominfo, noise_info=obs_info['noise_info'], libdir_suffix=libdir_suffix)
                obs_info['noise_info'].update({'noise_lib':noise_lib})
                self.noise_lib = noise_lib
            self.obs_lib = Xobs(maps=DNaV, sky_lib=self.sky_lib, geominfo=geominfo, CMB_info=copy.deepcopy(CMB_info), obs_info=obs_info)
        
        self.obs_info = obs_info
        self.CMB_info = self.obs_lib.CMB_info
        self.sec_info = self.pri_lib.sec_info if 'pri_lib' in self.__dict__ else None
        self.operator_info = operator_info

        self.flavour = flavour
        self.maps = maps
        self.geominfo = self.obs_lib.geominfo # Data_container() needs this. I let obs_lib decide the final geominfo.
        self.spin = self.CMB_info.get('spin', 0)
        self.lm_max = self.CMB_info.get('lm_max', DNaV)
        self.space = self.CMB_info.get('space', 'alm')
        self.libdir = self.CMB_info.get('libdir', DNaV)
        self.fns = self.CMB_info.get('fns', DNaV)

        self.transfunction = self.obs_info['transfunction']
        self.noise_lib = self.obs_lib.noise_lib
        self.nlev = obs_info['noise_info']['nlev']

        self.operator_order = operator_order


    def get_sim_sky(self, idx, space, field, spin):
        return self.sky_lib.get_sim_sky(idx=idx, space=space, field=field, spin=spin)

    def get_sim_pri(self, idx, space, field, spin):
        return self.pri_lib.get_sim_pri(idx=idx, space=space, field=field, spin=spin)
    
    def get_sim_obs(self, idx, space, field, spin):
        return self.obs_lib.get_sim_obs(idx=idx, space=space, field=field, spin=spin)
    
    def get_sim_noise(self, idx, space, field, spin=2):
        return self.noise_lib.get_sim_noise(idx, spin=spin, space=space, field=field)
    
    def get_sim_sec(self, idx, space, secondary=None, component=None, return_nonrec=False):
        # NOTE I can request any index, but if fixed_secondary_seed is set, I always get the same secondary realization. pri
        if self.fixed_secondary_seed is not None:
            idx = self.fixed_secondary_seed
        return self.pri_lib.get_sim_sec(idx=idx, space=space, secondary=secondary, component=component, return_nonrec=return_nonrec)
    
    def get_fidCMB(self, idx, component):
        return self.cls_lib.get_fidCMB(idx=idx, component=component)

    def get_fidsec(self, idx, secondary=None, component=None, return_nonrec=False):
        return self.cls_lib.get_fidsec(idx=idx, secondary=secondary, component=component, return_nonrec=return_nonrec)
    
    def purgecache_all(self):
        libs = ['obs_lib', 'noise_lib', 'sky_lib', 'pri_lib']
        for lib in libs:
            if hasattr(self.__dict__.get(lib), 'cacher'):   # libs not built for this flavour hold the DNaV placeholder
                if len(list(self.__dict__[lib].cacher._cache.keys())) > 0:
                    print(f'DataSource: purging lib {lib} cachers to release memory: {list(self.__dict__[lib].cacher._cache.keys())}')
                    for key in np.copy(list(self.__dict__[lib].cacher._cache.keys())):
                        self.__dict__[lib].cacher.remove(key)

    def purgecache(self):
        libs = ['obs_lib', 'noise_lib', 'sky_lib', 'pri_lib'] #  'pri_lib'
        for lib in libs:
            if hasattr(self.__dict__.get(lib), 'cacher'):   # libs not built for this flavour hold the DNaV placeholder
                if len(list(self.__dict__[lib].cacher._cache.keys())) > 0:
                    log.info(f'DataSource: purging lib {lib} cachers to release memory: {list(self.__dict__[lib].cacher._cache.keys())}')
                    for key in np.copy(list(self.__dict__[lib].cacher._cache.keys())):
                        # log.info(f"removed {key}")
                        self.__dict__[lib].cacher.remove(key)


    def isdone(self, idx, field, spin, space='map', flavour='obs'):
        fn = '{}_space{}_spin{}_field{}_{}'.format(flavour, space, spin, field, idx)
        if self.obs_lib.cacher.is_cached(fn):
            return True
        if field == 'polarization':
            if self.libdir != DNaV and self.fns != DNaV:
                if os.path.exists(opj(self.libdir, self.CMB_info['fns']['Q'].format(idx))) and os.path.exists(opj(self.libdir, self.CMB_info['fns']['U'].format(idx))):
                    return True
        if field == 'temperature':
            if self.libdir != DNaV and self.fns != DNaV:
                if os.path.exists(opj(self.libdir, self.CMB_info['fns']['T'].format(idx))):
                    return True
        return False
        
    # compatibility with Plancklens
    def hashdict(self):
        return {}
    # compatibility with Plancklens
    def get_sim_tmap(self, idx):
        return self.get_sim_obs(idx=idx, space='map', field='temperature', spin=0)
    # compatibility with Plancklens
    def get_sim_pmap(self, idx):
        return self.get_sim_obs(idx=idx, space='map', field='polarization', spin=2)
    
    def print_info(self):
        print('Simhandler:')
        print('flavour:', self.flavour)
        print('CMB_info:', self.CMB_info)
        print('obs_info:', self.obs_info)
        print('sec_info:', self.sec_info)
        print('operator_info:', self.operator_info)
        print('geominfo:', self.geominfo)
        print('spin:', self.spin)
        print('lm_max:', self.lm_max)
        print('space:', self.space)
        print('libdir:', self.libdir)
        print('fns:', self.fns)


class anafast_clone():

    def __init__(self, geominfo):
        self.nside = geominfo[1]['nside']
        self.npixel = hp.nside2npix(self.nside)

    def map2alm(self, map, lmax, mmax, nthreads):
        return hp.map2alm(map, lmax=lmax)

    def map2alm_spin(self, map, spin, lmax, mmax, nthreads):
        return hp.map2alm_spin(map, lmax=lmax, spin=spin)

    def alm2map(self, alm, lmax, mmax, nthreads):
         return hp.alm2map(alm, lmax=lmax, nside=self.nside)

    def alm2map_spin(self, alm, spin, lmax, mmax, nthreads):
        return hp.alm2map_spin(alm, lmax=lmax, spin=spin, nside=self.nside)

    def npix(self):
        return self.npixel

def get_geom(geominfo):
    return lp_get_geom(geominfo)
    # return anafast_clone(geominfo)