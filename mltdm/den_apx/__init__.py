# -*- coding: utf-8 -*-
"""mltdm.den_apx: the altitude-PCA-XGBoost (OH_sur) thermospheric density model.

ln rho(h, X) = mu(h) + sum_k a_k(X) v_k(h)        density surrogate (PCA, 10 modes)
             + delta_O(X) * f_O(h, X)             oxygen-fraction correction
             + delta_H(X) * g(h)                  heating-mode correction

Usage::

    import mltdm.den_apx as den_apx
    den_apx.setup()                 # once: download and install the model + driver store
    m = den_apx.apx_den()

The prediction engine lives in :mod:`mltdm.den_apx.apx_model`
(``load_horizon(h).predict_points(X, alt)`` / ``.predict_profile(X, alts)``).

Note: as in den_fx, ``den_apx.apx_den`` and ``den_apx.setup`` are the class and
the function; get the modules with ``importlib.import_module('mltdm.den_apx.apx_den')``.
Importing this package loads no model and does not access the network
itself (importing :mod:`mltdm` resolves the Zenodo link of mltdm.yaml once,
see :mod:`mltdm.config`); it only prints a hint if the model or the driver
store is missing. A missing driver store is downloaded from Zenodo
(:func:`download_feat`; built from the sources if that fails) and updated on
first use (:func:`load_feat`), with network access.
"""
from pathlib import Path

from .apx_den import apx_den
from .setup import setup
from .apx_feat import build_feat, download_feat, load_feat, update_feat

__all__ = ["apx_den", "setup", "build_feat", "download_feat", "load_feat", "update_feat",
           "missing_files"]


def missing_files(c_dat=None) -> list:
    """Files required to run den_apx that do not exist (model VERSION.json, driver store)."""
    if c_dat is None:
        import mltdm
        c_dat = mltdm.c_dat
    d = Path(c_dat['data_dir'])
    req = [d / c_dat.get('apx_model_dir', 'apx_model') / 'VERSION.json',
           d / c_dat.get('apx_feat', 'apx_feat.hdf')]
    return [f for f in req if not f.exists()]


def _setup_hint(c_dat=None) -> bool:
    """Print how to run setup() if required files are missing; True if a hint was printed."""
    m_f = missing_files(c_dat)
    if m_f:
        print('Some files required for running the den_apx model are missing:')
        for f in m_f:
            print(f'\t{f}')
        print('Run setup() to download and install them:')
        print('\timport mltdm.den_apx as den_apx')
        print('\tden_apx.setup()')
        print('or install from a local copy of the archive:')
        print("\tden_apx.setup(archive='path/to/apx_model.tar.gz')")
    return bool(m_f)


def _safe_setup_hint(c_dat=None) -> bool:
    """:func:`_setup_hint` that never raises (a broken configuration must not break the import)."""
    try:
        return _setup_hint(c_dat)
    except Exception as err:            # noqa: BLE001 - e.g. no data_dir in mltdm.yaml
        try:
            print(f'den_apx: could not check for the required files ({type(err).__name__}: {err}); '
                  'check data_dir in mltdm.yaml, then run den_apx.setup().')
        except Exception:               # noqa: BLE001
            pass
        return False


_safe_setup_hint()
