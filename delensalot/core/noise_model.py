import numpy as np
import healpy as hp
from delensalot.utils import read_map


class NoiseModel:
    """White noise model in plancklens ninv conventions, footprint included.

    nlev:          {'T': float, 'P': float} muK-arcmin, level where rhits = 1; 'P' means QQ = UU, QU = 0
    footprint_fn:  binary map (path or array), None = full sky
    rhits_fn:      relative hits, max 1 (path or array), None = homogeneous
    niv_maps:      external inverse pixel variance, either {'T', 'P'} (QQ = UU)
                   or {'T', 'QQ', 'QU', 'UU'} (plancklens 3-entry form); replaces nlev x rhits
    """
    def __init__(self, geominfo, nlev, footprint_fn=None, rhits_fn=None, niv_maps=None):
        assert geominfo[0] == 'healpix', "only healpix for now"
        for f in ('T', 'P'):
            assert np.isscalar(nlev[f]), "white noise only: nlev must be a scalar per field"
        if niv_maps is not None:
            assert set(niv_maps) in ({'T', 'P'}, {'T', 'QQ', 'QU', 'UU'}), niv_maps.keys()
        self.nside = geominfo[1]['nside']
        self.npix = hp.nside2npix(self.nside)
        self.pix_area = hp.nside2pixarea(self.nside, degrees=True) * 3600  # arcmin^2
        self.nlev = dict(nlev)
        self.footprint_fn = footprint_fn
        self.rhits_fn = rhits_fn
        self.niv_maps = niv_maps
        self._sums = {}
        if rhits_fn is not None:
            # NOTE convention: N^-1 propto rhits / max(rhits). Until all inputs follow it, require max = 1.
            assert np.isclose(np.max(read_map(rhits_fn)), 1.), "rhits must be normalised to max = 1"

    @property
    def footprint(self):
        if self.footprint_fn is None:
            return None
        fp = read_map(self.footprint_fn)
        assert np.all((fp == 0) | (fp == 1)), "footprint must be binary"
        return fp

    @property
    def is_isotropic(self):
        """Homogeneous full-sky noise: N^-1 is diagonal in harmonic space too."""
        return self.footprint_fn is None and self.rhits_fn is None and self.niv_maps is None

    def _factors(self, key):
        """List of factors whose product is one plancklens ninv entry."""
        if self.niv_maps is not None:
            facs = [self.niv_maps[key]]
        else:
            facs = [np.array([self.pix_area / self.nlev[key] ** 2])]
            if self.rhits_fn is not None:
                facs.append(self.rhits_fn)        # relative hits: more hits -> more weight
        if self.footprint_fn is not None:
            facs.append(self.footprint_fn)
        return facs

    def niv_desc(self, field, full_map=False):
        """plancklens ninv: 'T' -> [entry]; 'P' -> [entry] (QQ = UU) or [QQ, QU, UU].
        full_map: append a ones-map if no factor is a pixel map (plancklens infers nside from the map length)."""
        if field == 'T' or self.niv_maps is None or 'P' in self.niv_maps:
            entries = [self._factors(field)]
        else:
            entries = [self._factors('QQ'), self._factors('QU'), self._factors('UU')]
        if full_map and self.is_isotropic:
            entries = [e + [np.ones(self.npix)] for e in entries]
        return entries

    def _sum_and_nobs(self, field):
        """Sum of the (Q/U-averaged) inverse variance and number of observed pixels."""
        if field not in self._sums:
            entries = [read_map(e) for e in self.niv_desc(field)]
            niv = entries[0] if len(entries) == 1 else 0.5 * (entries[0] + entries[2])
            if niv.size == 1:   # homogeneous full sky
                self._sums[field] = (float(niv[0]) * self.npix, self.npix)
            else:
                self._sums[field] = (float(np.sum(niv)), int(np.count_nonzero(niv)))
        return self._sums[field]

    def nlev_patch(self, field):
        """Effective level in the observed region -> isotropic filters, QE ftebl, MAP curvature."""
        s, n = self._sum_and_nobs(field)
        return np.sqrt(self.pix_area / (s / n))

    def nlev_harmonic_diag(self, field):
        """plancklens nlev_febl: full-sky equivalent level, f_sky included -> diagonal CG preconditioners."""
        s, _ = self._sum_and_nobs(field)
        return 10800. / np.sqrt(s / (4. * np.pi)) / np.pi