# -*- coding: utf-8 -*-
"""User API of the den_apx (OH_sur) density model: class :class:`apx_den`.

Mirrors :class:`mltdm.den_fx.fx_den.fx_den` (grids, long DataFrames, a
den_fx-compatible ``"<alt> km den"`` column on map grids), with any altitude
100-700 km, forecast horizons 0-48 h and an issue-time forecast mode.

Conventions
-----------
* times: naive UTC ``datetime64[ns]`` (tz-aware input is converted with a warning);
* latitude -90..90 deg; longitude -180..180 or 0..360 deg, normalised to
  -180..180 (outputs carry the normalised longitude);
* altitude in km, 100..700 (``ValueError`` outside);
* density ``den`` in kg m^-3 and ``ln_den`` = ln(den), float64;
* local time ``lt`` is the **solar** (mean) local time UT + lon/15, as used
  by the model, not MLT.

Drivers and horizons
--------------------
``horizon`` mode (``issue_time=None``): every row uses the model of the fixed
trained horizon tau = ``horizon`` and the drivers known at t - tau.

Forecast mode (``issue_time=I``): per row the lead is L = t - I (hours) and
tau = :meth:`apx_den.horizon_for` (L), the smallest trained horizon >= L
(never smaller: that would read drivers after I). Drivers are read at
t - tau <= I; the code checks that every driver row used has T <= I.

``prelim``: near-real-time driver rows (Kyoto real-time Dst, CelesTrak F10.7)
are refused unless ``prelim=True``; the output ``prelim`` column flags them.
``prelim=False`` does not mean final: the most recent OMNI2 Dst is quick-look
data and can be revised (updates of the driver store pick revisions up).

Driver store: requests beyond its coverage update it (``update=True``; a
failed update warns and the existing store is used); updates are throttled
per source (see :func:`apx_feat.update_feat`, ``force=True``). Driver rows are
cached per object (see :class:`apx_den`).

Plotting methods (``plot_*``) import matplotlib when called; cartopy is
imported only by :meth:`apx_den.plot_dgeo`.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from mltdm.subsol import subsol
from mltdm.den_apx import apx_feat as af
from mltdm.den_apx import apx_model as am
from mltdm.den_apx import _plot as _pl

HORIZONS = am.HORIZONS
ALT_MIN, ALT_MAX = 100.0, 700.0
MAX_LEAD_H = max(HORIZONS)
_NS_PER_H = 3_600_000_000_000
#: driver cache: a new request is loaded together with the cached one
#: (union) if the union spans at most this; otherwise it replaces the cache
CACHE_JOIN = pd.Timedelta(days=30)


# ─────────────────────────────────────────────────────────────────────────────
# Input handling
# ─────────────────────────────────────────────────────────────────────────────
def _to_naive_utc(time, name="time") -> pd.DatetimeIndex:
    """Datetimes (scalar or array; str, Timestamp, datetime, np.datetime64) -> naive UTC index.

    tz-aware values are converted to UTC with a warning; a mix of zones (or of
    naive and aware values) is converted with a warning, naive values being UTC.
    The strings "now" and "today" (case-insensitive) are UTC (pandas would
    read them as local time). Lists of strings in different formats are
    parsed as ISO 8601, else element by element (``format="mixed"``).
    """
    if isinstance(time, (pd.Series, pd.Index)):
        vals = time
    elif np.ndim(time) == 0:
        vals = [time]
    else:
        vals = time if isinstance(time, np.ndarray) else list(time)
    vals = af._sub_special(vals)
    t = None
    err0 = None
    for kw in ({}, {"format": "ISO8601"}, {"format": "mixed"}):
        try:
            t = pd.DatetimeIndex(pd.to_datetime(vals, **kw))
            break
        except (ValueError, TypeError) as err:
            if err0 is None:
                err0 = err
    mixed_tz = t is None
    if mixed_tz:
        try:
            t = pd.DatetimeIndex(pd.to_datetime(vals, utc=True))
        except (ValueError, TypeError):
            try:
                t = pd.DatetimeIndex(pd.to_datetime(vals, utc=True, format="mixed"))
            except (ValueError, TypeError):
                raise ValueError(f"{name}: could not convert to datetimes ({err0})") from None
        warnings.warn(f"{name}: mixed time zones (or naive and tz-aware values); converted "
                      "to naive UTC, naive values taken as UTC", stacklevel=3)
    if t.tz is not None:
        if not mixed_tz:
            warnings.warn(f"{name}: tz-aware times converted to naive UTC", stacklevel=3)
        t = t.tz_convert("UTC").tz_localize(None)
    if t.hasnans:
        raise ValueError(f"{name}: missing (NaT) times")
    return t.astype("datetime64[ns]")


def _check_lat(lat) -> np.ndarray:
    lat = np.asarray(lat, dtype=float)
    if not np.all(np.isfinite(lat)) or np.any(np.abs(lat) > 90):
        raise ValueError("latitude must be finite and within -90..90 degrees")
    return lat


def _norm_lon(lon) -> np.ndarray:
    """-180..180 or 0..360 -> -180..180 (180 < lon <= 360 maps to lon - 360)."""
    lon = np.asarray(lon, dtype=float)
    if not np.all(np.isfinite(lon)):
        raise ValueError("longitude must be finite")
    return af._norm_lon(lon)


def _wrap_lon(lon) -> np.ndarray:
    """Any longitude -> [-180, 180)."""
    return (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0


def _check_alt(alt, name="alt") -> np.ndarray:
    alt = np.asarray(alt, dtype=float)
    if not np.all(np.isfinite(alt)) or np.any(alt < ALT_MIN) or np.any(alt > ALT_MAX):
        raise ValueError(f"{name} must be within {ALT_MIN:g}..{ALT_MAX:g} km "
                         f"(got {np.nanmin(alt):g}..{np.nanmax(alt):g})")
    return alt


def _check_alts(alts) -> np.ndarray:
    a = _check_alt(np.atleast_1d(alts), "alts")
    if a.ndim != 1:
        raise ValueError("alts must be one-dimensional")
    if len(a) > 1:
        d = np.diff(a)
        if not (np.all(d > 0) or np.all(d < 0)):
            raise ValueError("alts must be strictly monotonic")
    return a


def _scalar_alt(alt) -> float:
    """Map altitude: a single number (km, 100..700); a one-element list/array is accepted."""
    if np.ndim(alt) != 0 and np.size(alt) == 1:
        alt = np.asarray(alt).reshape(()).item()
    if np.ndim(alt) != 0:
        raise ValueError(f"alt must be a single altitude (km), got {alt!r}; for several "
                         f"altitudes call once per altitude or use pred_den_profile")
    return float(_check_alt(alt))


_FREQ_UNITS = {"H": "h", "T": "min", "S": "s"}


def _norm_freq(freq):
    """den_fx-era upper-case frequency units ("1H", "15T", "30S") -> "1h", "15min", "30s".

    pandas >= 3 rejects them (2.x warns); other frequencies pass unchanged.
    """
    if isinstance(freq, str):
        m = re.fullmatch(r"\s*([+-]?\d*\.?\d*)\s*(H|T|S)\s*", freq)
        if m:
            return f"{m.group(1)}{_FREQ_UNITS[m.group(2)]}"
    return freq


def _ut_hours(t: pd.DatetimeIndex) -> np.ndarray:
    return (t.hour + t.minute / 60 + t.second / 3600 + t.microsecond / 3.6e9).to_numpy(float)


def _solar_lt(t: pd.DatetimeIndex, lon) -> np.ndarray:
    """Mean solar local time (h) = UT + lon/15, as in the model features."""
    return (_ut_hours(t) + np.asarray(lon, float) / 15.0) % 24.0


def _lon_from_lt(t: pd.DatetimeIndex, lt) -> np.ndarray:
    """Longitude (-180..180) where the solar local time is ``lt`` at UT ``t``."""
    return _wrap_lon(15.0 * (np.asarray(lt, float) - _ut_hours(t)))


def horizon_for(lead_h) -> int:
    """Smallest trained horizon tau >= ``lead_h`` (hours); ValueError if lead < 0 or > 48 h."""
    L = float(lead_h)
    if not np.isfinite(L) or L < 0 or L > MAX_LEAD_H:
        raise ValueError(f"lead time {lead_h!r} h outside 0..{MAX_LEAD_H} h (trained horizons "
                         f"{HORIZONS})")
    return int(next(h for h in HORIZONS if h >= L))


def _horizons_for_ns(lead_ns: np.ndarray) -> np.ndarray:
    """Vectorised :func:`horizon_for` on exact integer leads (ns)."""
    lead_ns = np.asarray(lead_ns, dtype=np.int64)
    bad = (lead_ns < 0) | (lead_ns > MAX_LEAD_H * _NS_PER_H)
    if bad.any():
        lh = lead_ns[bad] / _NS_PER_H
        raise ValueError(f"{int(bad.sum())} target time(s) have a lead time outside 0..{MAX_LEAD_H} h "
                         f"from the issue time (leads {lh.min():g} .. {lh.max():g} h); no trained "
                         f"horizon may be used (rule: smallest trained horizon >= lead)")
    edges = np.asarray(HORIZONS, dtype=np.int64) * _NS_PER_H
    return np.asarray(HORIZONS)[np.searchsorted(edges, lead_ns, side="left")]


def _causal_table(table: pd.DataFrame, issue: pd.Timestamp) -> pd.DataFrame:
    """Driver rows available at or before the issue time."""
    return table.loc[table.index <= issue]


# ─────────────────────────────────────────────────────────────────────────────
# The model class
# ─────────────────────────────────────────────────────────────────────────────
def _default_device() -> str:
    """mltdm.yaml ``apx_device`` (auto | cuda | cpu), default ``auto``."""
    import mltdm
    return str(mltdm.c_dat.get("apx_device", "auto") or "auto")


class apx_den:
    """The OH_sur thermospheric density model (den_apx).

    Parameters
    ----------
    n_lat : int
        Geographic grid: ``2*n_lat`` latitudes -89..89; polar grid: ``n_lat``
        rings (radii 0.999..0.001, lat = arccos(radius)), as fx_den.
    n_lon : int
        Geographic grid longitudes -179..179.
    n_lt : int
        Polar grid solar-local-time sectors, ``linspace(0, 24, n_lt, endpoint=False)``.
    alt : float
        Default map altitude (km) for :meth:`pred_den_geo` / :meth:`pred_den_lt`.
    alts : array-like, optional
        Default profile altitude grid (km); 100..700 every 10 km.
    device : {"auto", "cpu", "cuda"}, optional
        XGBoost device, passed to :func:`apx_model.load_horizon`. Default
        (None): mltdm.yaml ``apx_device`` (``auto`` if not set); an explicit
        argument wins.
    feat_path : path, optional
        Driver store (default ``data_dir/apx_feat.hdf``), passed to :func:`apx_feat.load_feat`.
    update : bool
        Let :func:`apx_feat.load_feat` update the store when a request goes
        beyond its coverage (network; failed updates warn and the existing
        store is used). False: use the store as it is -- but a *missing*
        store is still obtained, as in ``load_feat``: downloaded from Zenodo
        (``download_feat``), else built from OMNI2/Kyoto/CelesTrak (network).

    Models are loaded lazily, once per horizon.

    Driver cache: the driver rows read for a request are kept on
    ``self.feat`` and reused while they cover later requests; rows that hold
    prelim (near-real-time) drivers are re-read after
    :data:`apx_feat.UPDATE_MIN_INTERVAL` (the store may have been updated).
    To force a reload (e.g. after ``update_feat(force=True)`` in the same
    session) set ``self.feat = None`` or make a new object. The store
    itself is updated at most as often as the per-source throttles of
    :func:`apx_feat.update_feat` allow.

    Missing drivers: the XGBoost engine (:mod:`apx_model`) would predict
    silently from NaN features (XGBoost missing-value handling); this class
    refuses such rows via :func:`apx_feat.check_coverage` (``strict=True``)
    or returns NaN for them (``strict=False``).
    """

    HORIZONS = HORIZONS

    def __init__(self, n_lat: int = 30, n_lon: int = 24, n_lt: int = 24, alt: float = 400.,
                 alts=None, device: str | None = None, feat_path=None, update: bool = True):
        self.n_lat = int(n_lat)
        self.n_lon = int(n_lon)
        self.n_lt = int(n_lt)
        self.alt = float(_check_alt(alt))
        self.alts = _check_alts(np.arange(100.0, 701.0, 10.0) if alts is None else alts)
        self.device = _default_device() if device is None else device
        self.feat_path = feat_path
        self.update = update
        self.models = {}
        self.feat = None            # cached driver table
        self._feat_span = None      # (lo, hi) T span the cached table covers (loaded span)
        self._feat_req = None       # (lo, hi) of the load_feat request it answers
        self._feat_time = None      # when it was loaded (naive UTC)
        self.feat_report = None
        self.north = True
        self.setup_grid()

    # ── grids (as fx_den) ───────────────────────────────────────────────────
    def setup_grid(self):
        """Polar (rings x solar LT) and geographic (lat x lon) grids, as in fx_den."""
        self.radii = np.linspace(0.999, 0.001, self.n_lat)
        self.satLat_N1 = np.degrees(np.arccos(self.radii))       # 1-D ring latitudes
        self.lt = np.linspace(0, 24, self.n_lt, endpoint=False)
        self.theta = self.lt * 2 * np.pi / 24
        self.radMesh, self.thtMesh = np.meshgrid(self.radii, self.theta, indexing="ij")
        self.satlt_mesh_N, self.LT_mesh = np.meshgrid(self.satLat_N1, self.lt, indexing="ij")
        self.satlt_mesh_S = -self.satlt_mesh_N
        self.satLat_N = self.satlt_mesh_N.flatten()
        self.satLat_S = self.satlt_mesh_S.flatten()
        self.satLT = self.LT_mesh.flatten()

        self.geoLat = np.linspace(-89., 89., self.n_lat * 2)
        self.geoLon = np.linspace(-179., 179., self.n_lon)
        self.geoLat_msh, self.geoLon_msh = np.meshgrid(self.geoLat, self.geoLon, indexing="ij")

    # ── horizons and models ─────────────────────────────────────────────────
    def horizon_for(self, lead_h) -> int:
        """Smallest trained horizon tau >= ``lead_h`` (h). ValueError if ``lead_h`` < 0 or > 48."""
        return horizon_for(lead_h)

    def _model(self, tau) -> am.ApxHorizon:
        tau = int(tau)
        if tau not in self.models:
            self.models[tau] = am.load_horizon(tau, device=self.device)
        return self.models[tau]

    # ── drivers ─────────────────────────────────────────────────────────────
    def _drivers(self, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DataFrame:
        """Driver rows with availability T in [lo, hi] (at least), cached on ``self.feat``.

        :func:`apx_feat.load_feat` (lo, hi) reads T in [lo - 50 h, hi]. The
        cached table is reused while its *loaded* span covers [lo, hi]: from
        lo - 50 h of the request it answered to min(hi, store coverage end)
        (a store that ends earlier, e.g. a failed update, is re-read next
        time), unless it holds prelim rows and was loaded more than
        :data:`apx_feat.UPDATE_MIN_INTERVAL` ago (the store may have been
        updated). On a reload the union with the previous *requested* span
        is loaded if it spans at most :data:`CACHE_JOIN` (alternating
        requests don't reload; the cache stays bounded); otherwise just
        [lo, hi].
        """
        now = af._utcnow()
        if self.feat is not None and self._feat_span is not None:
            a, b = self._feat_span
            fresh = (not bool(self.feat["prelim"].any())
                     or now - self._feat_time <= af.UPDATE_MIN_INTERVAL)
            if a <= lo and b >= hi and fresh:
                return self.feat
        if self.feat is not None and self._feat_req is not None:
            ulo, uhi = min(lo, self._feat_req[0]), max(hi, self._feat_req[1])
            if uhi - ulo <= CACHE_JOIN:
                lo, hi = ulo, uhi
        back = pd.Timedelta(hours=MAX_LEAD_H) + pd.Timedelta(af.SETTINGS.max_staleness)
        tab, rep = af.load_feat(lo, hi, update=self.update, path=self.feat_path)
        cov_end = rep.get("coverage_end")
        span = None
        if cov_end is not None:
            span = (lo - back, min(hi, pd.Timestamp(cov_end)))
        self.feat, self.feat_report = tab, rep
        self._feat_req, self._feat_span, self._feat_time = (lo, hi), span, now
        return tab

    def _features(self, t: pd.DatetimeIndex, lat, lon, horizon=0, issue_time=None,
                  prelim=False, strict=True):
        """Feature matrix and metadata for target rows.

        Returns
        -------
        X : DataFrame (n, 31) float32 (rows aligned to ``t``)
        taus : ndarray of int (n,) horizon used per row
        pr : ndarray of bool (n,) driver row is near-real-time
        miss : ndarray of bool (n,) no drivers (only with ``strict=False``)
        """
        n = len(t)
        forecast = issue_time is not None
        if forecast:
            if horizon not in (0, None):
                raise ValueError("give either horizon or issue_time, not both")
            iss = _to_naive_utc(issue_time, "issue_time")
            if len(iss) != 1:
                raise ValueError("issue_time must be a single time")
            issue = iss[0]
            lead_ns = (t.to_numpy() - issue.to_datetime64()).astype("timedelta64[ns]").astype(np.int64)
            taus = _horizons_for_ns(lead_ns)
        else:
            try:
                tau = am._check_horizon(horizon)
            except ValueError:
                raise ValueError(f"no trained model for horizon {horizon!r} h (trained: {HORIZONS}). "
                                 f"Use horizon_for(lead_h) to pick one, or give issue_time for "
                                 f"forecast mode.") from None
            taus = np.full(n, tau)
            issue = None

        X = pd.DataFrame(np.full((n, len(af.FEATURE_COLUMNS)), np.nan, np.float32),
                         columns=list(af.FEATURE_COLUMNS))
        pr = np.zeros(n, bool)
        miss = np.zeros(n, bool)
        if n == 0:
            return X, taus, pr, miss
        tiss = t - pd.to_timedelta(taus, unit="h")
        hi = issue if forecast else tiss.max()
        table = self._drivers(tiss.min() - pd.Timedelta(af.SETTINGS.max_staleness), hi)
        if forecast:
            table = _causal_table(table, issue)

        groups = [(tau, np.flatnonzero(taus == tau)) for tau in np.unique(taus)]
        # pass 1: features, prelim flags, causality assertion
        for tau, idx in groups:
            tg = t[idx]
            Xg, pg = af.features_for(tg, lat[idx], lon[idx], tau, table, return_prelim=True)
            if forecast:
                used = af.features_at(tg, pd.DataFrame({"_T": table.index}, index=table.index),
                                      tau)["_T"]
                used = pd.DatetimeIndex(used)
                if (used[~used.isna()] > issue).any():
                    raise AssertionError(f"causality violated: drivers after the issue time {issue} "
                                         f"used at horizon {tau} h")
            X.iloc[idx] = Xg.to_numpy()
            pr[idx] = pg                       # False where no driver row is used
        if pr.any() and not prelim:
            tt = t[pr]
            span = f"{tt.min()}" if tt.min() == tt.max() else f"{tt.min()} .. {tt.max()}"
            rep = self.feat_report or {}
            raise ValueError(
                f"{len(tt)} target time(s) ({span}) need near-real-time (preliminary) drivers "
                f"(Kyoto real-time Dst / CelesTrak F10.7; prelim rows from "
                f"{rep.get('prelim_start')}). Pass prelim=True to allow near-real-time drivers; "
                f"the output 'prelim' column then flags those rows.")
        # pass 2: coverage (missing drivers, F10.7 age)
        for tau, idx in groups:
            miss[idx] = af.check_coverage(t[idx], tau, table, strict=strict)
        pr &= ~miss
        return X, taus, pr, miss

    def _predict(self, X, taus, miss, alt=None, alts=None):
        """ln rho per row at ``alt`` (points, (n,)) or on the grid ``alts`` (profile, (n, m))."""
        n = len(X)
        out = np.full(n if alts is None else (n, len(alts)), np.nan)
        for tau in np.unique(taus):
            idx = np.flatnonzero((taus == tau) & ~miss)
            if len(idx) == 0:
                continue
            m = self._model(tau)
            if alts is None:
                out[idx] = m.predict_points(X.iloc[idx], np.broadcast_to(alt, (n,))[idx])
            else:
                out[idx] = m.predict_profile(X.iloc[idx], alts)
        return out

    def _parts(self, X, taus, miss, alts):
        n, k = len(X), len(alts)
        res = {c: np.full((n, k), np.nan) for c in ("surrogate", "f_O", "g")}
        res.update({c: np.full(n, np.nan) for c in ("delta_O", "delta_H")})
        for tau in np.unique(taus):
            idx = np.flatnonzero((taus == tau) & ~miss)
            if len(idx):
                p = self._model(tau).parts(X.iloc[idx], alts, grid=True)
                for c in res:
                    res[c][idx] = p[c]
        return res

    @staticmethod
    def _broadcast(t, *arrs):
        """Broadcast a time index and 1-D/scalar arrays to a common length."""
        arrs = [np.atleast_1d(np.asarray(a, float)) for a in arrs]
        shapes = [(len(t),)] + [a.shape for a in arrs]
        if any(len(s) != 1 for s in shapes):
            raise ValueError("inputs must be scalars or one-dimensional")
        try:
            (n,) = np.broadcast_shapes(*shapes)
        except ValueError:
            raise ValueError(f"inputs of incompatible lengths {[s[0] for s in shapes]}") from None
        tt = t if len(t) == n else pd.DatetimeIndex(np.repeat(t.to_numpy(), n))
        return (tt, *[np.broadcast_to(a, (n,)).copy() for a in arrs])

    @staticmethod
    def _out(t, lat, lon, alt, ln, taus, pr, extra=None):
        d = {"DateTime": pd.DatetimeIndex(t).astype("datetime64[ns]"),
             "lat": np.asarray(lat, float), "lon": np.asarray(lon, float)}
        if extra:
            d.update(extra)
        ln = np.asarray(ln, float)
        d.update({"alt": np.asarray(alt, float), "den": np.exp(ln), "ln_den": ln,
                  "horizon_h": np.asarray(taus, int), "prelim": np.asarray(pr, bool)})
        return pd.DataFrame(d)

    @staticmethod
    def _times(sdate, edate, freq):
        """``[sdate]`` (one or more times) or ``date_range(sdate, edate, freq)``.

        With ``edate``, ``sdate`` and ``edate`` must be single times and
        ``edate >= sdate``; den_fx-style upper-case units ("1H") are accepted.
        """
        s = _to_naive_utc(sdate, "sdate")
        if edate is None:
            return s
        e = _to_naive_utc(edate, "edate")
        if len(s) != 1 or len(e) != 1:
            raise ValueError("with edate, sdate and edate must be single times (for a list of "
                             "times pass them as sdate with edate=None)")
        if e[0] < s[0]:
            raise ValueError(f"edate {e[0]} is before sdate {s[0]}")
        return pd.date_range(s[0], e[0], freq=_norm_freq(freq)).astype("datetime64[ns]")

    # ── points ──────────────────────────────────────────────────────────────
    def pred_den(self, time, lat, lon, alt, horizon=0, issue_time=None, prelim: bool = False,
                 strict: bool = True) -> pd.DataFrame:
        """Density at points (vectorised; scalars broadcast).

        Parameters
        ----------
        time : datetime-like or array
            Target times (naive UTC; tz-aware converted with a warning).
        lat, lon, alt : float or array
            Latitude (deg), longitude (deg, -180..180 or 0..360), altitude (km, 100..700).
        horizon : int
            Trained horizon (h) in horizon mode: drivers known at t - horizon.
        issue_time : datetime-like, optional
            Forecast mode: per row tau = horizon_for(t - issue_time); drivers <= issue_time.
        prelim : bool
            Allow near-real-time drivers (else ValueError if any is needed).
        strict : bool
            False: rows without drivers get NaN density (with a warning) instead of an error.

        Returns
        -------
        DataFrame: DateTime, lat, lon, alt, den (kg m^-3), ln_den, horizon_h, prelim
        """
        t = _to_naive_utc(time)
        t, lat, lon, alt = self._broadcast(t, lat, lon, alt)
        lat, lon, alt = _check_lat(lat), _norm_lon(lon), _check_alt(alt)
        X, taus, pr, miss = self._features(t, lat, lon, horizon, issue_time, prelim, strict)
        ln = self._predict(X, taus, miss, alt=alt)
        return self._out(t, lat, lon, alt, ln, taus, pr)

    def pred_den_orb(self, spos: pd.DataFrame, horizon=0, issue_time=None, prelim: bool = False,
                     strict: bool = True) -> pd.DataFrame:
        """Density along an orbit.

        ``spos`` holds ``DateTime``, ``lat``, ``lon`` (deg) and ``alt`` (km).
        Returns a copy of ``spos`` (index kept, input not modified) with
        columns ``den``, ``ln_den``, ``horizon_h`` and ``prelim`` added.
        """
        need = ["DateTime", "lat", "lon", "alt"]
        miss_cols = [c for c in need if c not in spos.columns]
        if miss_cols:
            raise KeyError(f"spos is missing column(s) {miss_cols}; needs {need}")
        r = self.pred_den(spos["DateTime"], spos["lat"].to_numpy(), spos["lon"].to_numpy(),
                          spos["alt"].to_numpy(), horizon=horizon, issue_time=issue_time,
                          prelim=prelim, strict=strict)
        out = spos.copy()
        for c in ("den", "ln_den", "horizon_h", "prelim"):
            out[c] = r[c].to_numpy()
        return out

    # ── maps ────────────────────────────────────────────────────────────────
    def pred_den_geo(self, sdate, edate=None, alt=None, freq="1h", horizon=0, issue_time=None,
                     prelim: bool = False, strict: bool = True) -> pd.DataFrame:
        """Geographic maps at one altitude.

        Times: ``[sdate]`` (one or more times) or ``date_range(sdate, edate,
        freq)`` (single ``sdate`` <= ``edate``; den_fx-style "1H" is read as
        "1h"). ``alt`` is a single altitude (km). Per time the
        rows follow the (2*n_lat, n_lon) lat x lon mesh (``indexing="ij"``,
        latitude-major), so ``den.reshape(2*n_lat, n_lon)`` gives one map.

        Returns a long DataFrame: DateTime, lat, lon, alt, den, ln_den, sbslon
        (subsolar longitude), horizon_h, prelim and the den_fx-style alias
        column ``f"{alt:g} km den"`` (= den).
        """
        alt = self.alt if alt is None else _scalar_alt(alt)
        times = self._times(sdate, edate, freq)
        ng = self.geoLat_msh.size
        t = pd.DatetimeIndex(np.repeat(times.to_numpy(), ng))
        lat = np.tile(self.geoLat_msh.ravel(), len(times))
        lon = np.tile(self.geoLon_msh.ravel(), len(times))
        X, taus, pr, miss = self._features(t, lat, lon, horizon, issue_time, prelim, strict)
        ln = self._predict(X, taus, miss, alt=alt)
        _, sbs = subsol(times.to_numpy())
        out = self._out(t, lat, lon, np.full(len(t), alt), ln, taus, pr)
        out.insert(out.columns.get_loc("horizon_h"), "sbslon", np.repeat(np.atleast_1d(sbs), ng))
        out[f"{alt:g} km den"] = out["den"]
        return out

    def pred_den_lt(self, sdate, edate=None, alt=None, hemisphere="North", freq="1h", horizon=0,
                    issue_time=None, prelim: bool = False, strict: bool = True) -> pd.DataFrame:
        """Polar maps in solar local time at one altitude.

        Times and ``alt`` as :meth:`pred_den_geo`.
        Grid: ``n_lat`` rings x ``n_lt`` solar-local-time sectors (``self.lt``),
        northern or southern hemisphere (stored as ``self.north``). Per time
        the longitude of each sector is 15*(lt - UT_hours), normalised to
        -180..180; rows follow the (n_lat, n_lt) mesh (ring-major), so
        ``den.reshape(n_lat, n_lt)`` gives one map.

        Returns a long DataFrame: DateTime, lat, lt, lon, alt, den, ln_den,
        horizon_h, prelim and the alias column ``f"{alt:g} km den"``.
        """
        h = str(hemisphere).upper()
        if h not in ("NORTH", "SOUTH", "N", "S"):
            raise ValueError("hemisphere must be 'North' or 'South'")
        north = h.startswith("N")
        self.north = north
        alt = self.alt if alt is None else _scalar_alt(alt)
        times = self._times(sdate, edate, freq)
        ng = self.satLT.size
        t = pd.DatetimeIndex(np.repeat(times.to_numpy(), ng))
        lat = np.tile(self.satLat_N if north else self.satLat_S, len(times))
        lt = np.tile(self.satLT, len(times))
        lon = _lon_from_lt(t, lt)
        X, taus, pr, miss = self._features(t, lat, lon, horizon, issue_time, prelim, strict)
        ln = self._predict(X, taus, miss, alt=alt)
        out = self._out(t, lat, lon, np.full(len(t), alt), ln, taus, pr)
        out.insert(out.columns.get_loc("lat") + 1, "lt", lt)
        out[f"{alt:g} km den"] = out["den"]
        return out

    # ── profiles and slices (profile route) ─────────────────────────────────
    def pred_den_profile(self, time, lat, lon, alts=None, horizon=0, issue_time=None,
                         prelim: bool = False, parts: bool = False,
                         strict: bool = True) -> pd.DataFrame:
        """Altitude profiles at one or more (time, lat, lon) points (scalars broadcast).

        Rows: point-major, then altitude (``den.reshape(n_points, len(alts))``).

        ``H_eff`` (km) is the effective density scale height -1 / (d ln rho / dh),
        computed with ``np.gradient`` along the requested altitude grid
        (central differences inside, first-order one-sided differences at the
        two end altitudes), so its accuracy follows the grid spacing (10 km
        default) and is lowest at the ends. NaN if ``alts`` has one value.

        Returns
        -------
        DataFrame: DateTime, lat, lon, alt, den, ln_den, H_eff, horizon_h, prelim;
        with ``parts=True`` also surrogate, f_O, delta_O, delta_H, g
        (ln_den = surrogate + delta_O*f_O + delta_H*g; with ``parts=True``
        ln_den is computed from the parts, which runs the regressors once).
        """
        alts = self.alts if alts is None else _check_alts(alts)
        t = _to_naive_utc(time)
        t, lat, lon = self._broadcast(t, lat, lon)
        lat, lon = _check_lat(lat), _norm_lon(lon)
        X, taus, pr, miss = self._features(t, lat, lon, horizon, issue_time, prelim, strict)
        if parts:
            p = self._parts(X, taus, miss, alts)
            # same operation order as ApxHorizon.predict_profile
            ln = p["surrogate"] + (p["delta_O"][:, None] * p["f_O"] + p["delta_H"][:, None] * p["g"])
        else:
            p = None
            ln = self._predict(X, taus, miss, alts=alts)
        return self._long_profile(t, lat, lon, alts, ln, taus, pr, p)

    def _long_profile(self, t, lat, lon, alts, ln, taus, pr, parts=None, extra=None):
        n, m = ln.shape
        if m > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                heff = -1.0 / np.gradient(ln, alts, axis=1)
        else:
            heff = np.full((n, m), np.nan)
        rep = lambda a: np.repeat(np.asarray(a), m)                     # noqa: E731
        ex = {k: rep(v) for k, v in (extra or {}).items()}
        out = self._out(rep(t.to_numpy()), rep(lat), rep(lon), np.tile(alts, n), ln.ravel(),
                        rep(taus), rep(pr), extra=ex)
        out.insert(out.columns.get_loc("ln_den") + 1, "H_eff", heff.ravel())
        if parts is not None:
            for c in ("surrogate", "f_O", "delta_O", "delta_H", "g"):
                v = parts[c]
                out[c] = v.ravel() if v.ndim == 2 else rep(v)
        return out

    def pred_den_altlat(self, time, lon=None, lt=None, lats=None, alts=None, horizon=0,
                        issue_time=None, prelim: bool = False, strict: bool = True) -> pd.DataFrame:
        """Altitude-latitude slice at a fixed longitude or a fixed solar local time.

        Give exactly one of ``lon`` (deg) or ``lt`` (solar local time, h; the
        longitude is 15*(lt - UT_hours) at each time). ``time`` may hold
        several times. ``lats`` defaults to ``linspace(-89, 89, 2*n_lat)``,
        ``alts`` to ``self.alts``.

        Rows per time: latitude-major, then altitude, so
        ``den.reshape(len(lats), len(alts))`` gives one slice
        (``pcolormesh(lats, alts, Z.T)``).

        Returns a long DataFrame: DateTime, lat, lon, lt, alt, den, ln_den,
        horizon_h, prelim.
        """
        if (lon is None) == (lt is None):
            raise ValueError("give exactly one of lon or lt")
        lats = self.geoLat if lats is None else _check_lat(np.atleast_1d(lats))
        if lats.ndim != 1:
            raise ValueError("lats must be one-dimensional")
        alts = self.alts if alts is None else _check_alts(alts)
        times = _to_naive_utc(time)
        t = pd.DatetimeIndex(np.repeat(times.to_numpy(), len(lats)))
        lat = np.tile(lats, len(times))
        if lon is not None:
            if np.ndim(lon) != 0:
                raise ValueError("lon must be a scalar")
            lon_ = np.full(len(t), float(_norm_lon(lon)))
            lt_ = _solar_lt(t, lon_)
        else:
            if np.ndim(lt) != 0:
                raise ValueError("lt must be a scalar")
            if not np.isfinite(float(lt)):
                raise ValueError("lt must be finite")
            lt_ = np.full(len(t), float(lt) % 24.0)
            lon_ = _lon_from_lt(t, lt_)
        X, taus, pr, miss = self._features(t, lat, lon_, horizon, issue_time, prelim, strict)
        ln = self._predict(X, taus, miss, alts=alts)
        out = self._long_profile(t, lat, lon_, alts, ln, taus, pr, extra={"lt": lt_})
        return out.drop(columns="H_eff")

    # ── plots (matplotlib; cartopy only in plot_dgeo) ───────────────────────
    def plot_dgeo(self, den: pd.DataFrame, ax=None, fig=None, date=None, log: bool = True,
                  colorbar: bool = True, **kw):
        """Geographic map of one time of :meth:`pred_den_geo` output (cartopy).

        Parameters
        ----------
        den : DataFrame
            :meth:`pred_den_geo` output of this object (same grid).
        ax, fig : matplotlib axes / figure, optional
            Default ``plt.gca()`` / the figure of ``ax``. An axes that is not a
            cartopy GeoAxes is replaced by a PlateCarree GeoAxes at the same
            position (a GeoAxes is used as it is, any projection).
        date : datetime-like, optional
            Time to plot (default: the first time in ``den``).
        log : bool
            Colour by log10(density) (default) or density.
        colorbar : bool
            Add a colourbar (default). False, e.g. when drawing again on the
            same axes (each call would add another colourbar).
        **kw
            Passed to ``pcolormesh``.

        ``den`` must be the unsorted output for this grid: its latitudes and
        longitudes are checked (ValueError otherwise).

        Coastlines, labelled gridlines (latitude labels on the left only), the night side (``Nightshade``) and
        the subsolar meridian (dashed, from ``sbslon``) are drawn; cartopy may
        download Natural Earth coastlines on first draw.

        Returns
        -------
        QuadMesh (the mappable).
        """
        import cartopy.crs as ccrs
        from cartopy.feature.nightshade import Nightshade
        from cartopy.mpl.geoaxes import GeoAxes

        ax, fig = _pl.axes_fig(ax, fig)
        rows, d = _pl.select_time(den, date)
        z = _pl.grid_values(rows, self.geoLat_msh.shape, log, "plot_dgeo")
        _pl.check_grid(rows, [("lat", self.geoLat_msh, "latitudes"),
                              ("lon", self.geoLon_msh, "longitudes")], "plot_dgeo")
        if not isinstance(ax, GeoAxes):
            ax = _pl.replace_axes(ax, fig, projection=ccrs.PlateCarree())
        pc = ccrs.PlateCarree()
        im = ax.pcolormesh(self.geoLon_msh, self.geoLat_msh, z, transform=pc, **kw)
        ax.set_global()
        ax.coastlines()
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)
        gl.right_labels = False                     # would sit under the colourbar
        ax.add_feature(Nightshade(d.to_pydatetime(), alpha=0.25))
        sbs = float(rows["sbslon"].iloc[0]) if "sbslon" in rows else float(subsol(d.to_datetime64())[1])
        ax.plot([sbs, sbs], [-90, 90], ls="--", lw=2.5, color="#3fd7f3", transform=pc,
                zorder=max(c.zorder for c in ax.get_children()) + 1)
        alt = float(rows["alt"].iloc[0])
        ax.set_title(f"Density at {alt:g} km: {_pl.date_txt(d)} ({_pl.horizon_txt(rows)})"
                     f"{_pl.prelim_txt(rows)}")
        if colorbar:
            fig.colorbar(im, ax=ax, label=_pl.cbar_label(log), shrink=0.8, pad=0.02)
        return im

    def plot_dpolar(self, den: pd.DataFrame, ax=None, fig=None, date=None,
                    theta_offset: float = -0.5 * np.pi, log: bool = True, colorbar: bool = True,
                    **kw):
        """Polar map in solar local time of one time of :meth:`pred_den_lt` output.

        As den_fx ``plot_dpolar``: theta = solar local time (``lt*2*pi/24``),
        with the default ``theta_offset`` LT 00 at the bottom, 06 right, 12 top
        and 18 left (counter-clockwise); radius = latitude, the pole at the
        centre (North: 90 -> 0; South: -90 -> 0, same LT layout). The
        hemisphere is taken from the latitudes in ``den``. A non-polar ``ax``
        is replaced by a polar axes at the same position.

        Parameters as :meth:`plot_dgeo` (including ``colorbar``); ``**kw`` go
        to ``pcolormesh``. Latitudes and local times of ``den`` are checked
        against this grid (ValueError otherwise).

        Returns
        -------
        QuadMesh (the mappable).
        """
        ax, fig = _pl.axes_fig(ax, fig)
        rows, d = _pl.select_time(den, date)
        shape = self.satlt_mesh_N.shape
        z = _pl.grid_values(rows, shape, log, "plot_dpolar")
        north = bool(np.nanmean(rows["lat"].to_numpy(float)) >= 0)
        _pl.check_grid(rows, [("lat", self.satlt_mesh_N if north else self.satlt_mesh_S,
                               "latitudes"),
                              ("lt", self.LT_mesh, "local times")], "plot_dpolar")
        if ax.name != "polar":
            ax = _pl.replace_axes(ax, fig, projection="polar")
        r = self.satlt_mesh_N if north else self.satlt_mesh_S
        im = ax.pcolormesh(self.thtMesh, r, z, **kw)
        if north:
            ax.set_rlim(bottom=90, top=0)
        else:
            ax.set_rlim(bottom=-90, top=0)
        ax.set_theta_offset(theta_offset)
        ax.set_xticks(np.radians([0, 90, 180, 270]))
        ax.set_xticklabels(["00", "06", "12", "18"])
        ax.set_rticks([80, 60, 40, 20] if north else [-80, -60, -40, -20])
        ax.set_rlabel_position(315.0)                 # radial labels along LT 21 (night side)
        ax.tick_params(axis="y", labelsize="small")
        ax.grid(True, alpha=0.4)
        alt = float(rows["alt"].iloc[0])
        hemi = "North" if north else "South"
        ax.set_title(f"{hemi}, {alt:g} km, solar LT: {_pl.date_txt(d)} ({_pl.horizon_txt(rows)})"
                     f"{_pl.prelim_txt(rows)}")
        if colorbar:
            fig.colorbar(im, ax=ax, label=_pl.cbar_label(log), pad=0.1)
        return im

    def plot_profile(self, prof: pd.DataFrame, ax=None, fig=None, show_heff: bool = True, **kw):
        """Density profiles of :meth:`pred_den_profile` output.

        One line per (DateTime, lat, lon) point: density (log x axis) against
        altitude; a legend is drawn for 2..10 points. With ``show_heff`` a
        second panel (appended to the right of ``ax``, sharing the altitude
        axis) shows ``H_eff`` (km). ``**kw`` go to the density lines (``plot``).

        Returns
        -------
        (ax_den, ax_heff) : tuple of Axes; ``ax_heff`` is None when ``show_heff=False``.
        """
        ax, fig = _pl.axes_fig(ax, fig)
        if len(prof) == 0:
            raise ValueError("empty DataFrame: nothing to plot")
        keys = ["DateTime", "lat", "lon"]
        groups = list(prof.groupby(keys, sort=False))
        axh = None
        if show_heff:
            from mpl_toolkits.axes_grid1 import make_axes_locatable
            axh = make_axes_locatable(ax).append_axes("right", size="45%", pad=0.15, sharey=ax)
        for (t, la, lo), g in groups:
            lab = f"{_pl.date_txt(t)}, {la:.1f}°, {lo:.1f}°"
            ln, = ax.plot(g["den"].to_numpy(float), g["alt"].to_numpy(float), label=lab, **kw)
            if axh is not None and "H_eff" in g:
                axh.plot(g["H_eff"].to_numpy(float), g["alt"].to_numpy(float),
                         color=ln.get_color(), ls=ln.get_linestyle())
        ax.set_xscale("log")
        ax.set_xlabel(_pl.LIN_LABEL)
        ax.set_ylabel("altitude [km]")
        ax.grid(True, which="both", alpha=0.3)
        if 1 < len(groups) <= 10:
            ax.legend(fontsize="small")
        if axh is not None:
            axh.set_xlabel("H_eff [km]")
            axh.tick_params(labelleft=False)
            axh.grid(True, alpha=0.3)
        times = pd.DatetimeIndex(prof["DateTime"])
        tt = _pl.date_txt(times.min()) if times.min() == times.max() else \
            f"{_pl.date_txt(times.min())} .. {_pl.date_txt(times.max())}"
        ax.set_title(f"Density profile: {tt} ({_pl.horizon_txt(prof)}){_pl.prelim_txt(prof)}",
                     loc="left")
        return ax, axh

    def plot_altlat(self, sl: pd.DataFrame, ax=None, fig=None, log: bool = True, date=None,
                    contours: bool = True, colorbar: bool = True, **kw):
        """Altitude-latitude slice of one time of :meth:`pred_den_altlat` output.

        ``pcolormesh`` of latitude (x) by altitude (y); with ``contours`` and
        ``log``, labelled log10-density contours (integer and half levels) are
        overlaid. ``colorbar=False`` adds no colourbar. ``**kw`` go to
        ``pcolormesh``. ``sl`` must be the unsorted output of
        :meth:`pred_den_altlat` (layout checked; ValueError otherwise).

        Returns
        -------
        QuadMesh (the mappable).
        """
        ax, fig = _pl.axes_fig(ax, fig)
        rows, d = _pl.select_time(sl, date)
        lats, alts = _pl.slice_shape(rows, "plot_altlat")
        z = _pl.grid_values(rows, (len(lats), len(alts)), log, "plot_altlat").T
        im = ax.pcolormesh(lats, alts, z, **kw)
        if contours and log and np.isfinite(z).any() and min(z.shape) > 1:
            lo, hi = np.nanmin(z), np.nanmax(z)
            lev = np.arange(np.ceil(2 * lo) / 2, hi, 0.5)
            if len(lev):
                cs = ax.contour(lats, alts, z, levels=lev, colors="k", linewidths=0.6, alpha=0.6)
                ax.clabel(cs, fmt="%g", fontsize=7)
        ax.set_xlabel("latitude [°]")
        ax.set_ylabel("altitude [km]")
        lon = float(rows["lon"].iloc[0])
        lt = float(rows["lt"].iloc[0]) if "lt" in rows else float(_solar_lt(pd.DatetimeIndex([d]), lon)[0])
        ax.set_title(f"LT {lt:.1f} h, lon {lon:.1f}°: {_pl.date_txt(d)} "
                     f"({_pl.horizon_txt(rows)}){_pl.prelim_txt(rows)}")
        if colorbar:
            fig.colorbar(im, ax=ax, label=_pl.cbar_label(log))
        return im

    def plot_dorbit(self, orb: pd.DataFrame, ax=None, fig=None, obs_col=None, **kw):
        """Density time series of :meth:`pred_den_orb` output (log y axis).

        ``obs_col``: name of a column of ``orb`` with observed density
        (kg m^-3) drawn for comparison. Rows that used near-real-time
        (prelim) drivers are shaded (each run from the midpoints with the
        neighbouring samples). ``**kw`` go to the model line (``plot``).

        Returns
        -------
        Line2D of the model density.
        """
        ax, fig = _pl.axes_fig(ax, fig)
        if len(orb) == 0:
            raise ValueError("empty DataFrame: nothing to plot")
        t = pd.DatetimeIndex(orb["DateTime"])
        if obs_col is not None:
            if obs_col not in orb:
                raise KeyError(f"obs_col {obs_col!r} not in orb")
            ax.plot(t, orb[obs_col].to_numpy(float), color="0.4", lw=1.0, label=str(obs_col))
        kw.setdefault("label", "den_apx")
        line, = ax.plot(t, orb["den"].to_numpy(float), **kw)
        if "prelim" in orb:
            for i, (a, b) in enumerate(_pl.runs(orb["prelim"].to_numpy(bool))):
                lo, hi = _pl.span_edges(t, a, b)
                ax.axvspan(lo, hi, color="orange", alpha=0.2, lw=0,
                           label="prelim drivers" if i == 0 else None)
        ax.set_yscale("log")
        ax.set_ylabel(_pl.LIN_LABEL)
        ax.set_xlabel("time (UTC)")
        ax.grid(True, which="both", alpha=0.3)
        if obs_col is not None or ("prelim" in orb and orb["prelim"].any()):
            ax.legend(fontsize="small")
        import matplotlib.dates as mdates
        loc = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.set_title(f"Density along orbit: {_pl.date_txt(t.min())} .. {_pl.date_txt(t.max())} "
                     f"({_pl.horizon_txt(orb)}){_pl.prelim_txt(orb)}")
        return line
