# -*- coding: utf-8 -*-
"""Prediction engine of the OH_sur density model (port of den_pcaxg's
``MultiModeSurrogateModel`` prediction path; den_pcaxg is not imported).

Per horizon ``h`` the model folder ``<data_dir>/apx_model/hHH/`` holds::

    manifest.json                     shapes in fitting order + metadata
    full_pca.npz                      density PCA (K = 10)
    full_coef00..09.ubj + .meta.json  XGBoost models for the PCA scores
    correction00.ubj + .meta.json     delta_O (pairs with shape 0, f_O)
    correction01.ubj + .meta.json     delta_H (pairs with shape 1, g)
    shape00/o_frac_pca.npz            oxygen-fraction PCA (K = 6)
    shape00/o_frac_coef00..05.ubj     XGBoost models for its scores

and::

    ln rho(h, X) = full_pca(h; a(X)) + delta_O(X) f_O(h, X) + delta_H(X) g(h)
    f_O(h, X)    = clip(o_frac_pca(h; b(X)), 0, 1)

The operation order follows REF (den_pcaxg.models) so results agree to float
round-off. Altitudes are not range-checked here (the spline extrapolates);
the user API validates them.

NaN features are **not** refused here: XGBoost treats them as missing values
and predicts silently. :class:`mltdm.den_apx.apx_den.apx_den` guards against
this with :func:`mltdm.den_apx.apx_feat.check_coverage` (error, or NaN rows
with ``strict=False``); callers of this engine must check their features.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

HORIZONS = (0, 1, 2, 3, 6, 9, 12, 18, 24, 36, 48)
DEFAULT_CHUNK = 200_000

# Caches, keyed on the resolved model folder. All access holds _LOCK.
_CACHE: dict = {}            # (h, device, model dir[, 'auto']) -> ApxHorizon
_AUTO_DEVICE: dict = {}      # model dir -> device chosen by device="auto"
_LOCK = threading.RLock()
_this = sys.modules[__name__]   # module alias: model_dir() is shadowed by load_horizon's argument

# xgboost's warning when predicting from host (numpy/pandas) data on the GPU
_MISMATCH_MSG = r'.*mismatched devices.*'


# ─────────────────────────────────────────────────────────────────────────────
# Locations
# ─────────────────────────────────────────────────────────────────────────────
def model_dir() -> Path:
    """Folder holding the unpacked model archive (``<data_dir>/apx_model``)."""
    import mltdm
    c_dat = mltdm.c_dat
    return Path(c_dat['data_dir']) / c_dat.get('apx_model_dir', 'apx_model')


def _model_format(mdir: Path) -> str:
    v = mdir / 'VERSION.json'
    if v.is_file():
        return json.loads(v.read_text()).get('model_format', 'ubj')
    return 'ubj'


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks (mirror den_pcaxg.pca / den_pcaxg.models)
# ─────────────────────────────────────────────────────────────────────────────
class _ProfilePCA:
    """PCA of ln-profiles on a fixed grid, evaluated off-grid by a cubic spline."""

    def __init__(self, alts, mean, components):
        self.alts = np.asarray(alts, dtype=float)
        self.mean_ = mean
        self.components_ = components
        self.n_components = components.shape[0]
        self._spline = CubicSpline(self.alts, np.column_stack([self.mean_, self.components_.T]), axis=0)

    @classmethod
    def from_npz(cls, path) -> "_ProfilePCA":
        with np.load(path) as z:
            if not np.isnan(z['ref_alt']):
                raise ValueError(f'{path}: reference-normalised PCA is not supported')
            obj = cls(z['alts'], z['mean'], z['components'])
            if obj.n_components != int(z['n_components']):
                raise ValueError(f'{path}: n_components does not match components')
        return obj

    def eval_at(self, scores, h) -> np.ndarray:
        """Each row at its own altitude, shape (n,)."""
        scores = np.atleast_2d(scores)
        h = np.broadcast_to(np.asarray(h, dtype=float), (scores.shape[0],))
        B = self._spline(h)
        return B[:, 0] + np.einsum('nk,nk->n', scores, B[:, 1:])

    def eval_grid(self, scores, alts) -> np.ndarray:
        """Every row on a common grid, shape (n, len(alts))."""
        B = self._spline(np.asarray(alts, dtype=float))
        return B[:, 0][None, :] + np.atleast_2d(scores) @ B[:, 1:].T


class _StaticShape:
    """Static correction shape g(h) (REF ``CorrectionShape``)."""

    def __init__(self, kind, alts=(), values=(), norm_alt=None):
        self.kind = kind
        self.alts = np.asarray(alts, dtype=float)
        self.values = np.asarray(values, dtype=float)
        self.norm_alt = norm_alt
        self._spl = None if kind == 'uniform' else CubicSpline(self.alts, self.values)

    def __call__(self, h) -> np.ndarray:
        h = np.asarray(h, dtype=float)
        if self.kind == 'uniform':
            return np.ones_like(h)
        return self._spl(h)

    def at(self, Xf, h) -> np.ndarray:
        return np.broadcast_to(self(np.asarray(h, float)), (len(Xf),)).astype(float)

    def on_grid(self, Xf, alts) -> np.ndarray:
        return np.broadcast_to(self(np.asarray(alts, float)), (len(Xf), len(alts))).astype(float)


class _Regressor:
    """An XGBoost model and its ordered feature columns."""

    def __init__(self, model, columns):
        self.model = model
        self.columns = list(columns)

    @classmethod
    def load(cls, stem: Path, fmt: str = 'ubj') -> "_Regressor":
        from xgboost import XGBRegressor
        path = stem.with_suffix(f'.{fmt}')
        if not path.is_file():
            alt = stem.with_suffix('.json' if fmt == 'ubj' else '.ubj')
            if not alt.is_file():
                raise FileNotFoundError(f'model file {path} not found')
            path = alt
        m = XGBRegressor()
        m.load_model(str(path))
        meta = json.loads(Path(str(stem) + '.meta.json').read_text())
        return cls(m, meta['columns'])

    def set_device(self, device: str) -> None:
        self.model.set_params(device=device)

    def predict(self, Xf: pd.DataFrame) -> np.ndarray:
        return self.model.predict(Xf[self.columns])


class _Coef:
    """PCA plus one regressor per score (REF ``CoefficientModels``)."""

    def __init__(self, pca: _ProfilePCA, regressors: list):
        self.pca, self.regressors = pca, regressors

    @classmethod
    def load(cls, d: Path, prefix: str, fmt: str) -> "_Coef":
        pca = _ProfilePCA.from_npz(d / f'{prefix}_pca.npz')
        regs = [_Regressor.load(d / f'{prefix}_coef{k:02d}', fmt) for k in range(pca.n_components)]
        return cls(pca, regs)

    def scores(self, Xf) -> np.ndarray:
        return np.column_stack([r.predict(Xf) for r in self.regressors])


class _PredictedShape:
    """State-dependent shape (the oxygen fraction f_O), clipped."""

    def __init__(self, coef: _Coef, kind='o_frac', clip=(0.0, 1.0)):
        self.coef, self.kind, self.clip = coef, kind, tuple(clip)

    def at(self, Xf, h) -> np.ndarray:
        h = np.broadcast_to(np.asarray(h, float), (len(Xf),))
        return np.clip(self.coef.pca.eval_at(self.coef.scores(Xf), h), *self.clip)

    def on_grid(self, Xf, alts) -> np.ndarray:
        return np.clip(self.coef.pca.eval_grid(self.coef.scores(Xf), alts), *self.clip)


# ─────────────────────────────────────────────────────────────────────────────
# One horizon
# ─────────────────────────────────────────────────────────────────────────────
class ApxHorizon:
    """The trained OH_sur model for one forecast horizon.

    ``X`` is a DataFrame holding (at least) the model's feature columns
    (``self.columns``); extra columns are ignored. Features are cast to float32
    and selected by name, in each model's stored order.
    """

    #: True if created by ``load_horizon(..., device='auto')``: a failing GPU
    #: prediction then falls back to the CPU instead of raising.
    auto_device = False

    def __init__(self, horizon_h, coef: _Coef, corrections: list, shapes: list,
                 device='cpu', path=None, manifest=None):
        if len(corrections) != len(shapes):
            raise ValueError('one correction model per shape')
        self.horizon_h = horizon_h
        self.coef, self.corrections, self.shapes = coef, corrections, shapes
        self.device = device
        self.path = path
        self.manifest = manifest or {}
        self.load_time_s = None
        cols = []
        for r in self.regressors():
            cols += [c for c in r.columns if c not in cols]
        self.columns = cols

    def __repr__(self):
        return f'ApxHorizon(h={self.horizon_h}, device={self.device!r}, path={str(self.path)!r})'

    def regressors(self) -> list:
        out = [*self.coef.regressors, *self.corrections]
        for s in self.shapes:
            if isinstance(s, _PredictedShape):
                out += s.coef.regressors
        return out

    # ── input handling ──────────────────────────────────────────────────────
    def _prep(self, X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError('X must be a pandas DataFrame with the model feature columns')
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise KeyError(f'X is missing {len(missing)} feature column(s) needed by horizon '
                           f'{self.horizon_h}: {missing}')
        return X[self.columns].astype(np.float32)

    def _xgb_ctx(self):
        """Silence xgboost's 'mismatched devices' warning when predicting from host data on GPU.

        Only that warning is filtered; other warnings still surface.
        """
        import contextlib
        if self.device == 'cpu':
            return contextlib.nullcontext()
        stack = contextlib.ExitStack()
        stack.enter_context(warnings.catch_warnings())
        warnings.filterwarnings('ignore', message=_MISMATCH_MSG)
        return stack

    def _run(self, fn):
        """Run ``fn()`` (a prediction) on this model's device.

        A model created by ``load_horizon(..., device='auto')`` on CUDA falls
        back to the CPU (once, with a message) if the GPU prediction fails,
        e.g. out of GPU memory; a forced device raises.
        """
        try:
            with self._xgb_ctx():
                return fn()
        except Exception as e:  # noqa: BLE001
            if not (self.auto_device and self.device != 'cpu' and _is_cuda_error(e)):
                raise
            print(f'den_apx: CUDA prediction failed for horizon {self.horizon_h} '
                  f'({_err_line(e)}); using the CPU for this model.')
            self.to_cpu()
        return fn()

    def to_cpu(self) -> None:
        """Move every regressor of this model to the CPU."""
        for r in self.regressors():
            r.set_device('cpu')
        self.device = 'cpu'

    @staticmethod
    def _chunks(n, chunk):
        chunk = int(chunk) if chunk else n
        chunk = max(chunk, 1)
        for i in range(0, n, chunk):
            yield slice(i, min(i + chunk, n))

    # ── REF prediction path (one chunk) ─────────────────────────────────────
    def _deltas(self, Xf) -> np.ndarray:
        return np.column_stack([r.predict(Xf) for r in self.corrections])

    def _points(self, Xf, h) -> np.ndarray:
        h = np.broadcast_to(np.asarray(h, float), (len(Xf),))
        U = np.column_stack([g.at(Xf, h) for g in self.shapes])
        return self.coef.pca.eval_at(self.coef.scores(Xf), h) + np.sum(self._deltas(Xf) * U, axis=1)

    def _profile(self, Xf, alts) -> np.ndarray:
        D = self._deltas(Xf)
        corr = sum(D[:, [k]] * g.on_grid(Xf, alts) for k, g in enumerate(self.shapes))
        return self.coef.pca.eval_grid(self.coef.scores(Xf), alts) + corr

    # ── public API ──────────────────────────────────────────────────────────
    def predict_points(self, X, alt, chunk=DEFAULT_CHUNK) -> np.ndarray:
        """ln rho (kg m^-3) at each row's altitude ``alt`` (km; scalar or length n), shape (n,)."""
        Xf = self._prep(X)
        n = len(Xf)
        alt = np.broadcast_to(np.asarray(alt, float), (n,))
        out = np.empty(n, dtype=float)

        def run():
            for s in self._chunks(n, chunk):
                out[s] = self._points(Xf.iloc[s], alt[s])
        self._run(run)
        return out

    def predict_profile(self, X, alts, chunk=DEFAULT_CHUNK) -> np.ndarray:
        """ln rho (kg m^-3) for every row on the altitude grid ``alts`` (km), shape (n, m)."""
        Xf = self._prep(X)
        alts = np.atleast_1d(np.asarray(alts, float))
        n = len(Xf)
        out = np.empty((n, len(alts)), dtype=float)

        def run():
            for s in self._chunks(n, chunk):
                out[s] = self._profile(Xf.iloc[s], alts)
        self._run(run)
        return out

    def parts(self, X, alt, grid=False, chunk=DEFAULT_CHUNK) -> dict:
        """Model components.

        ``grid=False`` (default): ``alt`` is per row (scalar or length n), like
        :meth:`predict_points`; ``surrogate``, ``f_O`` and ``g`` have shape (n,).
        ``grid=True``: ``alt`` is a common grid of m altitudes, like
        :meth:`predict_profile`; ``surrogate``, ``f_O`` and ``g`` have shape (n, m).
        ``delta_O`` and ``delta_H`` always have shape (n,).

        ln rho = surrogate + delta_O * f_O + delta_H * g (broadcast ``delta_*[:, None]`` on a grid).
        """
        Xf = self._prep(X)
        n = len(Xf)
        if grid:
            a = np.atleast_1d(np.asarray(alt, float))
            shp = (n, len(a))
        else:
            a = np.broadcast_to(np.asarray(alt, float), (n,))
            shp = (n,)
        sur, fo, g = (np.empty(shp) for _ in range(3))
        D = np.empty((n, len(self.corrections)))

        def run():
            for s in self._chunks(n, chunk):
                Xc = Xf.iloc[s]
                sc = self.coef.scores(Xc)
                if grid:
                    sur[s] = self.coef.pca.eval_grid(sc, a)
                    fo[s] = self.shapes[0].on_grid(Xc, a)
                    g[s] = self.shapes[1].on_grid(Xc, a)
                else:
                    sur[s] = self.coef.pca.eval_at(sc, a[s])
                    fo[s] = self.shapes[0].at(Xc, a[s])
                    g[s] = self.shapes[1].at(Xc, a[s])
                D[s] = self._deltas(Xc)
        self._run(run)
        return {'surrogate': sur, 'f_O': fo, 'delta_O': D[:, 0], 'delta_H': D[:, 1], 'g': g}


# ─────────────────────────────────────────────────────────────────────────────
# Loading and device selection
# ─────────────────────────────────────────────────────────────────────────────
def _check_horizon(h) -> int:
    """Validate one horizon (hours); return it as int.

    Accepts ints, integral floats, numpy integer/float scalars and 0-d arrays,
    and decimal strings such as ``'6'`` (shared with ``den_apx.setup``).
    """
    try:
        if np.ndim(h) != 0:
            raise TypeError
        hi = int(h)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'horizon {h!r} is not an integer; horizon must be one of '
                         f'{HORIZONS} (hours)') from None
    if not (bool(hi == h) or (isinstance(h, str) and str(hi) == h)):
        raise ValueError(f'horizon {h!r} is not an integer; horizon must be one of '
                         f'{HORIZONS} (hours)')
    if hi not in HORIZONS:
        raise ValueError(f'no trained model for horizon {h!r} h (horizon is not trained); '
                         f'trained horizons: {HORIZONS}')
    return hi


def _norm_device(device) -> str:
    """'auto', 'cpu', or a CUDA device ('gpu', 'CUDA', 'cuda:0' -> 'cuda'; 'cuda:1' kept)."""
    d = str(device).strip().lower()
    if d in ('auto', 'cpu'):
        return d
    m = re.fullmatch(r'(?:cuda|gpu)(?::(\d+))?', d)
    if m:
        return 'cuda' if m.group(1) in (None, '0') else f'cuda:{int(m.group(1))}'
    if d.startswith('cuda'):
        return d                # passed through; xgboost decides (and raises)
    raise ValueError(f"device must be 'auto', 'cpu' or 'cuda', got {device!r}")


def _err_line(e) -> str:
    msg = str(e).splitlines()[0][:200] if str(e) else ''
    return f'{type(e).__name__}: {msg}' if msg else type(e).__name__


def _is_cuda_error(e) -> bool:
    """An error that a CPU retry may fix: any XGBoostError, or a RuntimeError mentioning CUDA."""
    try:
        from xgboost.core import XGBoostError
    except ImportError:  # pragma: no cover
        XGBoostError = ()
    if XGBoostError and isinstance(e, XGBoostError):
        return True
    return isinstance(e, RuntimeError) and 'cuda' in str(e).lower()


def _try_device(reg: _Regressor, device: str) -> None:
    """Move ``reg`` to ``device`` and run a 1-row prediction (raises on failure)."""
    import xgboost
    reg.set_device(device)
    X1 = pd.DataFrame(np.zeros((1, len(reg.columns)), np.float32), columns=reg.columns)
    with xgboost.config_context(verbosity=0), warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=_MISMATCH_MSG)
        p = reg.predict(X1)
    if np.shape(p) != (1,):
        raise RuntimeError(f'unexpected test prediction shape {np.shape(p)} on {device}')


def _probe_cuda(hdir: Path, fmt: str) -> None:
    """1-row CUDA test prediction with one regressor of ``hdir`` (raises on failure)."""
    _try_device(_Regressor.load(hdir / 'full_coef00', fmt), 'cuda')


def _auto_device(hdir: Path, fmt: str, key: str) -> str:
    """Device for device='auto' in model folder ``key`` (probed once, then remembered)."""
    if key not in _AUTO_DEVICE:
        try:
            _probe_cuda(hdir, fmt)
            _AUTO_DEVICE[key] = 'cuda'
        except Exception as e:  # noqa: BLE001  any failure -> CPU
            print(f'den_apx: CUDA not usable ({_err_line(e)}); using the CPU.')
            _AUTO_DEVICE[key] = 'cpu'
    return _AUTO_DEVICE[key]


def _resolve_device(device: str, hdir: Path, fmt: str) -> str:
    """Normalised device; 'auto' is resolved by a (once per model folder) CUDA probe."""
    dev = _norm_device(device)
    if dev != 'auto':
        return dev
    return _auto_device(hdir, fmt, str(Path(hdir).parent.resolve()))


def _load(hdir: Path, h: int, fmt: str, device: str) -> ApxHorizon:
    t0 = time.perf_counter()
    man = json.loads((hdir / 'manifest.json').read_text())
    if man.get('kind') != 'multimode_surrogate':
        raise ValueError(f"{hdir}: unsupported model kind {man.get('kind')!r}")
    if 'horizon_h' in man and man['horizon_h'] != h:
        raise ValueError(f"{hdir}: manifest is for horizon {man['horizon_h']!r} h, not {h} h "
                         '(mis-copied model folder?); re-run den_apx.setup(force=True)')
    shapes = []
    for info in man['shapes']:
        if info.get('type') == 'predicted':
            shapes.append(_PredictedShape(_Coef.load(hdir / info['dir'], info['kind'], fmt),
                                          info['kind'], info['clip']))
        else:
            shapes.append(_StaticShape(info['kind'], info.get('alts', ()), info.get('values', ()),
                                       info.get('norm_alt')))
    if len(shapes) != 2 or not isinstance(shapes[0], _PredictedShape) or not isinstance(shapes[1], _StaticShape):
        raise ValueError(f'{hdir}: expected shapes [predicted o_frac, static g], got {man["shapes"]!r}')
    corrections = [_Regressor.load(hdir / f'correction{k:02d}', fmt) for k in range(len(shapes))]
    coef = _Coef.load(hdir, 'full', fmt)
    mod = ApxHorizon(man.get('horizon_h', h), coef, corrections, shapes, 'cpu', hdir, man)
    if device != 'cpu':
        regs = mod.regressors()
        try:
            _try_device(regs[0], device)
        except Exception as e:
            raise RuntimeError(f'den_apx: could not use device {device!r}: {e}') from e
        for r in regs[1:]:
            r.set_device(device)
        mod.device = device
    mod.load_time_s = time.perf_counter() - t0
    return mod


def _cache_key(h: int, dev: str, kdir: str, auto: bool) -> tuple:
    # CUDA models created by 'auto' (which may fall back to the CPU at predict
    # time) are kept apart from forced-'cuda' ones, which must keep raising.
    return (h, dev, kdir, 'auto') if auto and dev != 'cpu' else (h, dev, kdir)


def load_horizon(h, device='auto', model_dir=None) -> ApxHorizon:
    """Load (and cache) the model for horizon ``h`` (hours).

    Parameters
    ----------
    h : int
        Trained horizon, one of :data:`HORIZONS`.
    device : {'auto', 'cpu', 'cuda'}
        ``'auto'`` uses CUDA if a 1-row test prediction works, else the CPU
        (with a one-time message); if loading the horizon on CUDA, or a later
        GPU prediction, fails (e.g. out of GPU memory) that model falls back to
        the CPU. ``'cpu'`` / ``'cuda'`` force the device; a failing ``'cuda'``
        raises. ``'gpu'``, ``'CUDA'`` and ``'cuda:0'`` mean ``'cuda'``.
    model_dir : path, optional
        Folder with the unpacked archive (default :func:`model_dir`).

    Thread-safe: concurrent calls for the same model return one object.
    """
    h = _check_horizon(h)
    dev_req = _norm_device(device)
    mdir = Path(model_dir) if model_dir is not None else _this.model_dir()
    kdir = str(mdir.resolve())
    auto = dev_req == 'auto'
    with _LOCK:
        dev = _AUTO_DEVICE.get(kdir) if auto else dev_req
        if dev is not None:                      # fast path: no file access
            for key in ((_cache_key(h, dev, kdir, auto), (h, 'cpu', kdir)) if auto
                        else (_cache_key(h, dev, kdir, False),)):
                mod = _CACHE.get(key)
                if mod is not None and (not auto or key[1] == dev or mod.auto_device):
                    return mod

        hdir = mdir / f'h{h:02d}'
        if not (hdir / 'manifest.json').is_file():
            raise FileNotFoundError(f'den_apx model files not found in {hdir}. Run den_apx.setup() '
                                    'to download them:\n\timport mltdm.den_apx as den_apx\n\tden_apx.setup()')
        fmt = _model_format(mdir)
        if auto:
            dev = _auto_device(hdir, fmt, kdir)
        key = _cache_key(h, dev, kdir, auto)
        if key in _CACHE:
            return _CACHE[key]
        if not (auto and dev != 'cpu'):
            mod = _load(hdir, h, fmt, dev)
        else:
            try:
                mod = _load(hdir, h, fmt, dev)
            except Exception as e:  # noqa: BLE001  auto: CUDA load failed -> CPU
                key = (h, 'cpu', kdir)
                mod = _CACHE.get(key)
                if mod is None:
                    mod = _load(hdir, h, fmt, 'cpu')
                mod.auto_device = True           # marks the CPU fallback for the fast path
                print(f'den_apx: could not load horizon {h} on CUDA ({_err_line(e)}); '
                      'using the CPU for it.')
            else:
                mod.auto_device = True
        _CACHE[key] = mod
        return mod


def clear_cache(h=None, device=None) -> None:
    """Drop cached models (and the remembered 'auto' device choice).

    With no arguments everything is dropped and the next ``device='auto'``
    load probes CUDA again. ``h`` and/or ``device`` drop only the matching
    models (``device`` 'cpu' or 'cuda'; the 'auto' choice is kept).
    """
    with _LOCK:
        if h is None and device is None:
            _CACHE.clear()
            _AUTO_DEVICE.clear()
            return
        hh = None if h is None else _check_horizon(h)
        dd = None if device is None else _norm_device(device)
        for key in list(_CACHE):
            if (hh is None or key[0] == hh) and (dd is None or key[1] == dd):
                del _CACHE[key]
