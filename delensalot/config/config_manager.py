# config_manager.py
from dataclasses import dataclass

@dataclass(frozen=True)
class Bands:
    lm_max_sky: tuple
    lm_max_pri: tuple
    LM_max: tuple
    noisemodel_geominfo: tuple

    @classmethod
    def from_model(cls, cf):
        return cls(lm_max_sky=tuple(cf.analysis.lm_max_sky),
                   lm_max_pri=tuple(cf.analysis.lm_max_pri),
                   LM_max=tuple(cf.analysis.LM_max),
                   noisemodel_geominfo=cf.noisemodel.geominfo)
    

_global_config = None

def set_config(cf):
    global _global_config
    _global_config = Bands.from_model(cf)

def get_config():
    if _global_config is None:
        raise RuntimeError("Config has not been initialized.")
    return _global_config

def set_bands(lm_max_sky, lm_max_pri, LM_max, noisemodel_geominfo=None):
    """Set the bands directly, for tests and scripts that build operators without a full config."""
    global _global_config
    _global_config = Bands(lm_max_sky=tuple(lm_max_sky), lm_max_pri=tuple(lm_max_pri), LM_max=tuple(LM_max), noisemodel_geominfo=noisemodel_geominfo)