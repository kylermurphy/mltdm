# -*- coding: utf-8 -*-
"""Driver features for den_apx: causal derivation and the HDF feature store.

Derivation
----------
The functions in the first part of this module are verbatim ports of the
reference implementation (REF = ``den_pcaxg``, the package the OH_sur model
was trained with): ``den_pcaxg.drivers`` (``prepare_dst``, ``prepare_f107``,
``daily_from_hourly``, ``_dst_features``, ``_f107_features``,
``build_driver_table``) and ``den_pcaxg.features`` (``geo_time_features``,
``features_at``, ``build_features``), with REF's ``config.FeatureSettings``
defaults. They must stay numerically identical to REF (float32, 1e-5).

Every driver is indexed by its **availability time**:

* hourly Dst labelled at the start of hour H is available at H + 1 h;
* daily F10.7 for day D is available at D 20:00 + 2 h = D 22:00 UT.

Features for target time t at horizon tau use the latest driver row with
availability <= t - tau, and are NaN if that row is older than 2 h.

Store
-----
``data_dir/apx_feat.hdf`` (pandas HDF, ``format="table"``) holds

``raw_dst``   hourly ``DateTime`` (start of hour), ``Dst`` (float32), ``src``
``raw_f107``  daily ``Date``, ``F107`` (float32, OMNI2 = flux adjusted to 1 AU), ``src``
``drivers``   ``T`` (availability time), the 24 :data:`DRIVER_COLUMNS` (float32),
              ``prelim`` (bool), ``src_dst_last``, ``src_f107_last``, ``f107_T``
              (availability time of the F10.7 value carried in the row)
``meta``      one row, column ``json``: build/update times, versions, settings,
              coverage, last OMNI2 times, counts

Raw sources, in priority order (each fills only the times after the last
valid value of the sources above it):

* Dst: OMNI2 (``omni2``) -> Kyoto provisional (``kyoto_prov``) -> Kyoto
  real-time (``kyoto_rt``);
* F10.7: OMNI2 (``omni2``) -> CelesTrak observed ``F10.7_ADJ`` (``celestrak``).

OMNI2 files are streamed into memory and never written to disk. Only the
raw driver values derived from them are stored. :func:`build_feat` computes
the ``drivers`` table from the complete raw series. :func:`update_feat`
splices: it finds the availability time ``T_c`` of the earliest raw value
that was added, replaced, revised or removed (Dst label + 1 h, F10.7 date +
22 h), recomputes the drivers from the raw data starting :data:`WARMUP`
(365 days) before ``T_c`` and replaces the stored rows with ``T >= T_c``;
stored rows with ``T < T_c`` are kept bit for bit (by causality they cannot
change). The 13-day F10.7 EWMA needs ~220 days of warm-up to agree with a
full recompute to 1e-5 (the trailing windows are at most 81 days), so
spliced rows equal a full recompute to within float32 rounding (<= 1e-5).
A full recompute is done when the store has no drivers, its driver columns
(schema migration) or recorded settings differ from this version, or with
``update_feat(full_recompute=True)``.

Distribution: the store is published as its own file (``apx_feat.hdf``) in
the mltdm Zenodo record, next to ``apx_model.tar.gz``. :func:`load_feat`
downloads it (:func:`download_feat`) when no local store exists, and builds
it from the sources only if that fails.

``prelim`` marks driver rows at or after the availability of the earliest
near-real-time raw value (Kyoto real-time Dst, CelesTrak F10.7).
``prelim=False`` does **not** mean final: the most recent OMNI2 Dst is
itself quick-look data and can be revised; :func:`update_feat` picks up
such revisions (and provisional -> final replacements) when it re-streams
OMNI2.

Updates and robustness
----------------------
* :func:`load_feat` runs :func:`update_feat` only when a newer driver row
  can exist and not again within :data:`UPDATE_MIN_INTERVAL` (10 min); a
  failed update warns and the existing store is used.
* :func:`update_feat` throttles each source (unless ``force=True``):
  OMNI2 every :data:`OMNI2_MIN_INTERVAL` (6 h; retried after
  :data:`OMNI2_RETRY_INTERVAL`, 1 h, if the last OMNI2 fetch failed),
  Kyoto provisional every :data:`KYOTO_PROV_MIN_INTERVAL` (6 h), CelesTrak
  every :data:`CELESTRAK_MIN_INTERVAL` (3 h), Kyoto real-time on every
  update. Use ``update_feat(force=True)`` to fetch everything now.
* Builds, downloads and updates hold the lock file ``<store>.lock`` (stale
  after :data:`LOCK_STALE`); an update finding it held is skipped, a build
  or download waits. The store is written to a temporary file and replaced
  atomically. An update that changes no raw value rewrites only the
  ``meta`` record (fetch times), still via a temporary copy and an atomic
  replace.
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import os
import shutil
import socket
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import mltdm
from mltdm import io as mio
from mltdm.den_apx import _zenodo


# ─────────────────────────────────────────────────────────────────────────────
# Settings and column lists
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class FeatureSettings:
    """Driver-feature definitions (REF ``den_pcaxg.config.FeatureSettings`` defaults).

    REF's optional extra OMNI drivers (``include_omni``) are off in the trained
    model and are not ported.
    """

    dst_lags_h: tuple = (1, 2, 3, 6, 9, 12, 18, 24, 36, 48)
    dst_halflives: tuple = ("3h", "12h", "24h", "48h")
    dst_label: str = "start"            # OMNI hourly Dst is labelled at the start of its hour
    dst_min_window: str = "24h"
    f107_windows_d: tuple = (27, 54, 81)
    f107_halflife: str = "13D"
    f107_measure_hour: int = 20         # Penticton daily flux is measured around 20 UT
    f107_latency_h: int = 2
    max_staleness: str = "2h"           # how old a driver row may be before features become NaN
    max_f107_age: str = "72h"           # F10.7 older than this (at the issue time) is flagged


SETTINGS = FeatureSettings()

GEO_TIME_COLUMNS = ("lat", "slon", "clon", "slst", "clst", "sdoy", "cdoy")
DRIVER_COLUMNS = (
    "Dst", "Dst_lag1h", "Dst_lag2h", "Dst_lag3h", "Dst_lag6h", "Dst_lag9h",
    "Dst_lag12h", "Dst_lag18h", "Dst_lag24h", "Dst_lag36h", "Dst_lag48h",
    "Dst_ewm3h", "Dst_ewm12h", "Dst_ewm24h", "Dst_ewm48h",
    "dDst_1h", "dDst_3h", "dDst_ewm3h", "Dst_min24h",
    "F107", "F107_tr27d", "F107_tr54d", "F107_tr81d", "F107_ewm13D")
FEATURE_COLUMNS = GEO_TIME_COLUMNS + DRIVER_COLUMNS

#: sources of archive quality; any other ``src`` is near-real-time (prelim)
ARCHIVE_SOURCES = ("omni2", "kyoto_prov")
DST_SOURCES = ("omni2", "kyoto_prov", "kyoto_rt")      # priority order
F107_SOURCES = ("omni2", "celestrak")

DEFAULT_SDATE = "1995-01-01"
KYOTO_PROV_URL = "https://wdc.kugi.kyoto-u.ac.jp/dst_provisional/"

_SRC_LEN = 16           # min_itemsize of the string columns
_META_LEN = 8192
_COMPLEVEL = 2          # as den_fx

#: load_feat does not update again if the store was updated for a time
#: within this interval of the time now needed (avoids an update per call)
UPDATE_MIN_INTERVAL = pd.Timedelta("10min")

#: update_feat per-source throttle (ignored with ``force=True``): OMNI2 is
#: re-streamed at most this often
OMNI2_MIN_INTERVAL = pd.Timedelta("6h")
#: ... but retried after this if the last OMNI2 fetch failed (meta ``omni2_ok`` False)
OMNI2_RETRY_INTERVAL = pd.Timedelta("1h")
#: update_feat per-source throttle for Kyoto provisional Dst (changes about monthly);
#: Kyoto real-time Dst is fetched on every update
KYOTO_PROV_MIN_INTERVAL = pd.Timedelta("6h")
#: update_feat per-source throttle for CelesTrak F10.7
CELESTRAK_MIN_INTERVAL = pd.Timedelta("3h")

#: a store lock file (``<store>.lock``) older than this is stale (crashed process)
LOCK_STALE = pd.Timedelta("30min")
#: build_feat waits at most this long for another process holding the lock
LOCK_WAIT = pd.Timedelta("10min")
_LOCK_POLL_S = 2.0
#: ``<store>.*.tmp`` files (crashed writes) older than this are removed
TMP_MAX_AGE = pd.Timedelta("1h")
#: os.replace attempts on PermissionError (Windows: store open elsewhere)
REPLACE_TRIES = 10

#: update_feat splice: drivers are recomputed from the raw data starting this long
#: before the availability time of the earliest changed raw value (the 13-day
#: F10.7 EWMA needs ~220 days to agree with a full recompute to 1e-5; the
#: trailing windows are at most 81 days)
WARMUP = pd.Timedelta("365D")

#: load_feat: time of the last failed update attempt per store (this session)
_last_failed_update: dict = {}


# ─────────────────────────────────────────────────────────────────────────────
# Derivation: verbatim ports of REF den_pcaxg.drivers / den_pcaxg.features
# ─────────────────────────────────────────────────────────────────────────────
def _as_ns_index(s: pd.Series) -> pd.Series:
    """Port of REF ``den_pcaxg.drivers._as_ns_index``."""
    s = s.sort_index()
    s.index = pd.DatetimeIndex(s.index).astype("datetime64[ns]")
    return s


def prepare_dst(dst: pd.Series, label: str = "start") -> pd.Series:
    """Hourly Dst re-indexed to availability time.

    Port of REF ``den_pcaxg.drivers.prepare_dst``.

    Parameters
    ----------
    dst : Series
        Hourly Dst (nT) indexed by its time label. NaNs are dropped.
    label : {"start", "end"}
        ``"start"``: the label is the start of the averaging hour (OMNI convention),
        so the value is available one hour later. ``"end"``: already end-stamped.
    """
    if label not in {"start", "end"}:
        raise ValueError("label must be 'start' or 'end'")
    s = _as_ns_index(dst.dropna().astype("float32")).rename("Dst")
    if label == "start":
        s.index = s.index + pd.Timedelta(hours=1)
    return s


def prepare_f107(f107_daily: pd.Series, measure_hour: int = 20, latency_h: int = 2) -> pd.Series:
    """Daily F10.7 re-indexed to availability time (``date + measure_hour + latency``).

    Port of REF ``den_pcaxg.drivers.prepare_f107``.
    """
    s = f107_daily.dropna().astype("float32").rename("F107")
    idx = pd.DatetimeIndex(s.index).normalize() + pd.Timedelta(hours=measure_hour + latency_h)
    s.index = idx.astype("datetime64[ns]")
    return s.sort_index()


def daily_from_hourly(series: pd.Series) -> pd.Series:
    """Collapse an hourly series that repeats a daily value (e.g. OMNI F10.7) to one value per day.

    Port of REF ``den_pcaxg.drivers.daily_from_hourly`` (first non-NaN value of each date).
    """
    s = series.dropna()
    return s.groupby(pd.DatetimeIndex(s.index).normalize()).first()


def _dst_features(d: pd.Series, fs: FeatureSettings) -> pd.DataFrame:
    """Dst memory features evaluated at each availability time of ``d``.

    Port of REF ``den_pcaxg.drivers._dst_features``.
    """
    out = {"Dst": d}
    for lag in fs.dst_lags_h:                                   # value lag hours before issue
        out[f"Dst_lag{lag}h"] = d.shift(freq=pd.Timedelta(hours=lag)).reindex(d.index)
    for hl in fs.dst_halflives:                                 # exponentially weighted forcing history
        out[f"Dst_ewm{hl}"] = d.ewm(halflife=pd.Timedelta(hl), times=d.index).mean()
    dt_h = d.index.to_series().diff().dt.total_seconds().to_numpy() / 3600.0
    ddst = d.diff() / dt_h                                      # nT/h, robust to gaps
    out["dDst_1h"] = ddst
    out["dDst_3h"] = (d - d.shift(freq=pd.Timedelta(hours=3)).reindex(d.index)) / 3.0
    out["dDst_ewm3h"] = ddst.ewm(halflife=pd.Timedelta("3h"), times=d.index).mean()
    out[f"Dst_min{fs.dst_min_window}"] = d.rolling(fs.dst_min_window).min()   # current storm depth
    return pd.DataFrame(out, index=d.index)


def _f107_features(f: pd.Series, fs: FeatureSettings) -> pd.DataFrame:
    """Solar-flux features: latest daily value, trailing means, EWMA.

    Port of REF ``den_pcaxg.drivers._f107_features``.
    """
    out = {"F107": f}
    for w in fs.f107_windows_d:
        out[f"F107_tr{w}d"] = f.rolling(f"{w}D", min_periods=int(0.75 * w)).mean()
    out[f"F107_ewm{fs.f107_halflife}"] = f.ewm(halflife=pd.Timedelta(fs.f107_halflife), times=f.index).mean()
    return pd.DataFrame(out, index=f.index)


def build_driver_table(dst: pd.Series, f107: pd.Series,
                       settings: FeatureSettings | None = None) -> pd.DataFrame:
    """Continuous, causal driver-feature table indexed by availability time.

    Port of REF ``den_pcaxg.drivers.build_driver_table`` (without the optional
    extra OMNI drivers, which the trained model does not use).

    Parameters
    ----------
    dst : Series
        Output of :func:`prepare_dst`.
    f107 : Series
        Output of :func:`prepare_f107`.
    settings : FeatureSettings, optional
        Feature definitions; defaults to ``FeatureSettings()``.

    Returns
    -------
    DataFrame indexed by availability time ``T``. Row ``T`` only uses data known at ``T``.
    """
    fs = settings or FeatureSettings()
    tab = pd.merge_asof(_dst_features(dst, fs).reset_index(names="T"),
                        _f107_features(f107, fs).reset_index(names="T"),
                        on="T", direction="backward")
    return tab.set_index("T").astype("float32")


def geo_time_features(df: pd.DataFrame, time_col: str = "DateTime") -> pd.DataFrame:
    """Cyclically encoded geometry and time of the target points.

    Port of REF ``den_pcaxg.features.geo_time_features``.

    Parameters
    ----------
    df : DataFrame with columns ``time_col``, ``lat`` (deg), ``lon`` (deg, -180..180 or 0..360).

    Returns
    -------
    DataFrame with :data:`GEO_TIME_COLUMNS`, aligned to ``df`` by position.
    """
    t = pd.to_datetime(df[time_col])
    lon = df["lon"].to_numpy(dtype=float)
    ut_h = (t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600).to_numpy()
    lst = (ut_h + lon / 15.0) % 24.0                 # local solar (mean) time, hours
    doy = t.dt.day_of_year.to_numpy()
    return pd.DataFrame({
        "lat": df["lat"].to_numpy(dtype="float32"),
        "slon": np.sin(np.radians(lon)), "clon": np.cos(np.radians(lon)),
        "slst": np.sin(2 * np.pi * lst / 24), "clst": np.cos(2 * np.pi * lst / 24),
        "sdoy": np.sin(2 * np.pi * doy / 365.25), "cdoy": np.cos(2 * np.pi * doy / 365.25),
    }).astype("float32")


def features_at(times, table: pd.DataFrame, horizon_h: float = 0, max_staleness: str = "2h") -> pd.DataFrame:
    """Driver features for target ``times`` issued ``horizon_h`` hours earlier.

    Port of REF ``den_pcaxg.features.features_at``.

    Each target gets the latest driver row whose availability time is at or
    before ``t - horizon_h``. Rows older than the staleness limit become NaN, so
    data gaps are never silently filled with stale values. Daily F10.7 columns
    are unaffected by this limit, because they are carried inside each hourly Dst row.

    Returns a DataFrame aligned to ``times`` by position.
    """
    t = pd.to_datetime(pd.Series(np.asarray(times))).astype("datetime64[ns]")
    left = pd.DataFrame({"issue": (t - pd.Timedelta(hours=horizon_h)).to_numpy(),
                         "_pos": np.arange(len(t))}).sort_values("issue")
    right = table.reset_index(names="T")
    right["T"] = right["T"].astype("datetime64[ns]")
    out = pd.merge_asof(left, right.sort_values("T"), left_on="issue", right_on="T",
                        direction="backward", tolerance=pd.Timedelta(max_staleness))
    return out.sort_values("_pos").drop(columns=["_pos", "T", "issue"]).reset_index(drop=True)


def build_features(df: pd.DataFrame, table: pd.DataFrame, horizon_h: float = 0,
                   time_col: str = "DateTime", max_staleness: str = "2h") -> pd.DataFrame:
    """Full feature matrix: target geometry/time plus drivers known at ``t - horizon_h``.

    Port of REF ``den_pcaxg.features.build_features``.

    The result is aligned to ``df`` by position (index reset). Rows with missing
    drivers contain NaN; XGBoost handles them, or drop them with ``.dropna()``.
    """
    return pd.concat([geo_time_features(df, time_col),
                      features_at(df[time_col].to_numpy(), table, horizon_h, max_staleness)], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Features for den_apx
# ─────────────────────────────────────────────────────────────────────────────
def _special_time(x):
    """"now" / "today" (case-insensitive) -> naive UTC Timestamp; anything else unchanged.

    pandas parses these strings as *local* time; den_apx times are UTC.
    """
    if isinstance(x, str):
        s = x.strip().lower()
        if s == "now":
            return _utcnow()
        if s == "today":
            return _utcnow().normalize()
    return x


def _sub_special(vals):
    """Apply :func:`_special_time` to a scalar, list, array, Series or Index of times."""
    if isinstance(vals, str):
        return _special_time(vals)
    if isinstance(vals, (pd.Series, pd.Index)):
        if vals.dtype == object or pd.api.types.is_string_dtype(vals.dtype):
            return vals.astype(object).map(_special_time)
        return vals
    if isinstance(vals, np.ndarray):
        if vals.dtype.kind in "OU":
            out = np.empty(vals.shape, dtype=object)
            out.ravel()[:] = [_special_time(v) for v in vals.ravel()]
            return out
        return vals
    if isinstance(vals, (list, tuple)):
        return [_special_time(v) for v in vals]
    return vals


def _naive_utc(times) -> pd.DatetimeIndex:
    t = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(np.asarray(_sub_special(times)))))
    if t.tz is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t.astype("datetime64[ns]")


def _norm_lon(lon) -> np.ndarray:
    """Longitudes -180..180 unchanged; 180..360 mapped to -180..0. Raise outside -180..360."""
    lon = np.asarray(lon, dtype=float)
    if np.any(lon < -180) or np.any(lon > 360):
        raise ValueError("longitude must be within -180..180 or 0..360 degrees")
    return np.where(lon > 180, lon - 360.0, lon)


def features_for(times, lat, lon, horizon_h, table: pd.DataFrame,
                 max_staleness: str = "2h", return_prelim: bool = False):
    """The 31-column den_apx feature matrix for target points (REF ``build_features``).

    Parameters
    ----------
    times : array-like of datetimes
        Target times (naive UTC; tz-aware times are converted).
    lat, lon : array-like or scalar
        Latitude -90..90 and longitude (-180..180 or 0..360) in degrees.
    horizon_h : float
        Forecast horizon: drivers are read at availability <= t - horizon_h.
    table : DataFrame
        Driver table indexed by availability time ``T`` (from :func:`load_feat`
        or :func:`drivers_from_raw`); must hold :data:`DRIVER_COLUMNS`, and
        ``prelim`` if ``return_prelim``.
    max_staleness : str
        Driver rows older than this (relative to t - horizon_h) give NaN.
    return_prelim : bool
        Also return a boolean array: True where the driver row used is
        preliminary (built from near-real-time data).

    Returns
    -------
    X : DataFrame (n, 31), float32, columns :data:`FEATURE_COLUMNS`, aligned to ``times``
    prelim : ndarray of bool (n,), only if ``return_prelim``
    """
    t = _naive_utc(times)
    n = len(t)
    lat = np.broadcast_to(np.asarray(lat, dtype=float), (n,))
    if np.any(np.abs(lat) > 90):
        raise ValueError("latitude must be within -90..90 degrees")
    lon = np.broadcast_to(_norm_lon(lon), (n,))
    df = pd.DataFrame({"DateTime": t, "lat": lat, "lon": lon})
    X = build_features(df, table[list(DRIVER_COLUMNS)], horizon_h=horizon_h,
                       max_staleness=max_staleness)
    X = X[list(FEATURE_COLUMNS)].astype("float32")
    if not return_prelim:
        return X
    pr = features_at(t, table[["prelim"]].astype("float64"), horizon_h, max_staleness)["prelim"]
    return X, (pr.to_numpy() == 1.0)


def _missing_mask(times, horizon_h, table, max_staleness="2h") -> np.ndarray:
    """True where no driver row is within the staleness limit, or F10.7 is missing.

    NaN lag or trend features (a single missing Dst hour in the look-back) are
    allowed: XGBoost handles missing values, as in REF training.
    """
    f = features_at(_naive_utc(times), table[["Dst", "F107"]], horizon_h, max_staleness)
    return (f["Dst"].isna() | f["F107"].isna()).to_numpy()


def _time_ranges(t: pd.DatetimeIndex, gap="1h") -> list:
    """Collapse sorted unique times into [(start, end), ...] runs separated by > gap."""
    t = pd.DatetimeIndex(np.unique(t.to_numpy()))
    if len(t) == 0:
        return []
    brk = np.flatnonzero(np.diff(t.to_numpy()) > pd.Timedelta(gap).to_timedelta64())
    starts = np.r_[0, brk + 1]
    ends = np.r_[brk, len(t) - 1]
    return [(t[a], t[b]) for a, b in zip(starts, ends)]


def _ranges_txt(t) -> str:
    rng = _time_ranges(t)
    txt = ", ".join(f"{a} .. {b}" if a != b else f"{a}" for a, b in rng[:10])
    if len(rng) > 10:
        txt += f", ... ({len(rng)} ranges)"
    return txt


def f107_age(times, horizon_h, table: pd.DataFrame, max_staleness: str = "2h"):
    """Age of the F10.7 value used for each target time, and whether its row is prelim.

    The age is ``(t - horizon_h) - f107_T``, i.e. measured at the issue time
    the model sees. Returns ``(age, prelim)``: a ``TimedeltaIndex`` (NaT
    where no driver row is used) and a bool array; ``(None, None)`` if the
    table has no ``f107_T`` column (store written before it existed).
    """
    if "f107_T" not in table.columns:
        return None, None
    t = _naive_utc(times)
    right = pd.DataFrame({"f107_T": pd.DatetimeIndex(table["f107_T"]).astype("datetime64[ns]"),
                          "prelim": (table["prelim"].astype("float64") if "prelim" in table.columns
                                     else np.zeros(len(table)))}, index=table.index)
    f = features_at(t, right, horizon_h, max_staleness)
    issue = t - pd.Timedelta(hours=horizon_h)
    age = pd.TimedeltaIndex(issue.to_numpy() - pd.DatetimeIndex(f["f107_T"]).to_numpy())
    return age, (f["prelim"].to_numpy() == 1.0)


def check_coverage(times, horizon_h, table: pd.DataFrame, strict: bool = True,
                   max_staleness: str = "2h", max_f107_age: str | None = SETTINGS.max_f107_age,
                   realtime: bool = False):
    """Check that drivers exist for every target time at the given horizon.

    A target time is *missing* if no driver row has availability within
    ``max_staleness`` before ``t - horizon_h`` (a Dst gap longer than 2 h, or
    a time beyond the store's coverage), or if no F10.7 value is known yet.

    F10.7 age: the daily F10.7 is carried in every hourly driver row without
    an age limit (as in REF training), so a stalled F10.7 source would reuse
    the last value silently. For each target with drivers, the age of that
    F10.7 value at the issue time ``t - horizon_h`` is ``t - horizon_h -
    f107_T``. If it exceeds ``max_f107_age`` (default 72 h):

    * in real-time situations (the driver row used is prelim, in any mode,
      or ``realtime=True`` given explicitly) -> ``ValueError`` (a warning if
      ``strict=False``);
    * for archive (non-prelim) rows -> a warning only, also for historical
      forecasts from an issue time (training saw OMNI2's own F10.7 gaps, the
      longest 5 days, 2004-12-16 .. 20).

    Stale-F10.7 rows are not marked missing: their features are what REF
    would compute.

    Parameters
    ----------
    strict : bool
        True: raise ``ValueError`` listing the missing target-time ranges.
        False: warn and return the mask.
    max_f107_age : str or None
        F10.7 age limit; None disables the check.
    realtime : bool
        Treat every row as real-time for the F10.7 age check (explicit use
        only; :class:`apx_den` does not set it, the prelim flag decides).

    Returns
    -------
    ndarray of bool: True where drivers are missing (all False if complete).
    """
    t = _naive_utc(times)
    miss = _missing_mask(t, horizon_h, table, max_staleness)
    if miss.any():
        txt = _ranges_txt(t[miss])
        if len(table):
            cov = f"driver table covers T = {table.index.min()} .. {table.index.max()}"
        else:
            cov = "driver table is empty"
        msg = (f"No driver data for {int(miss.sum())} of {len(t)} target times at horizon "
               f"{horizon_h:g} h (target times {txt}); {cov}, max staleness {max_staleness}.")
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=2)
    if max_f107_age is not None:
        _check_f107_age(t, horizon_h, table, strict, max_staleness, max_f107_age, realtime, miss)
    return miss


def _check_f107_age(t, horizon_h, table, strict, max_staleness, max_f107_age, realtime, miss):
    age, pr = f107_age(t, horizon_h, table, max_staleness)
    if age is None:
        warnings.warn("driver table has no f107_T column (store written by an older mltdm); "
                      "F10.7 age not checked. Run den_apx.update_feat() to add it.", stacklevel=3)
        return
    lim = pd.Timedelta(max_f107_age)
    old = (age > lim) & ~miss            # NaT compares False
    if not old.any():
        return
    rt = old & (pr | bool(realtime))
    hist = old & ~rt
    amax = age[old].max()
    if rt.any():
        why = "realtime=True" if realtime else "near-real-time (prelim) driver rows"
        msg = (f"F10.7 is stale for {int(rt.sum())} of {len(t)} target times at horizon "
               f"{horizon_h:g} h ({why}; target times {_ranges_txt(t[rt])}): the latest F10.7 "
               f"value is up to {amax} old at the issue time (limit {max_f107_age}). The F10.7 "
               f"source may have stalled; run den_apx.update_feat() or check the source.")
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=3)
    if hist.any():
        warnings.warn(f"F10.7 is older than {max_f107_age} for {int(hist.sum())} historical "
                      f"target times at horizon {horizon_h:g} h (target times "
                      f"{_ranges_txt(t[hist])}; up to {age[hist].max()} old): a gap in the "
                      f"archive F10.7, the last value is carried forward as in training.",
                      stacklevel=3)


# ─────────────────────────────────────────────────────────────────────────────
# Drivers from raw series
# ─────────────────────────────────────────────────────────────────────────────
def _empty_raw_dst():
    return pd.DataFrame({"DateTime": pd.Series(dtype="datetime64[ns]"),
                         "Dst": pd.Series(dtype="float32"),
                         "src": pd.Series(dtype=object)})


def _empty_raw_f107():
    return pd.DataFrame({"Date": pd.Series(dtype="datetime64[ns]"),
                         "F107": pd.Series(dtype="float32"),
                         "src": pd.Series(dtype=object)})


def _avail_dst(t, fs=SETTINGS):
    return t + pd.Timedelta(hours=1) if fs.dst_label == "start" else t


def _avail_f107(d, fs=SETTINGS):
    return d + pd.Timedelta(hours=fs.f107_measure_hour + fs.f107_latency_h)


def drivers_from_raw(raw_dst: pd.DataFrame, raw_f107: pd.DataFrame,
                     settings: FeatureSettings | None = None) -> pd.DataFrame:
    """The ``drivers`` table from the raw series (REF ``build_driver_table`` + flags).

    Columns: the 24 :data:`DRIVER_COLUMNS` (float32), ``prelim``,
    ``src_dst_last`` (source of the row's own Dst value), ``src_f107_last``
    (source of the latest F10.7 available at ``T``) and ``f107_T``
    (datetime64[ns]: availability time, date + 22 h, of the F10.7 value the
    row carries; NaT before the first value); index ``T``.

    ``f107_T`` is not a model feature. REF carries the latest daily F10.7 in
    every hourly row with no age limit, so a stalled F10.7 source would
    silently reuse an old value; :func:`check_coverage` uses ``f107_T`` to
    detect that.

    ``prelim`` rule: a raw value is near-real-time if its ``src`` is not in
    :data:`ARCHIVE_SOURCES` (``omni2``, ``kyoto_prov``). EWMAs carry
    information forward indefinitely, so ``prelim`` is True for every row with
    ``T`` >= the availability time of the earliest near-real-time raw value
    (Dst: label + 1 h; F10.7: date + 22 h), and False before it.
    """
    fs = settings or SETTINGS
    rd = raw_dst.sort_values("DateTime")
    rf = raw_f107.sort_values("Date")
    dst = pd.Series(rd["Dst"].to_numpy(), index=pd.DatetimeIndex(rd["DateTime"]))
    f107 = pd.Series(rf["F107"].to_numpy(), index=pd.DatetimeIndex(rf["Date"]))
    tab = build_driver_table(prepare_dst(dst, fs.dst_label),
                             prepare_f107(f107, fs.f107_measure_hour, fs.f107_latency_h), fs)
    T = tab.index

    # sources: Dst row's own value; latest F10.7 available at T
    ds = pd.Series(rd["src"].astype(str).to_numpy(),
                   index=_avail_dst(pd.DatetimeIndex(rd["DateTime"]), fs).astype("datetime64[ns]"))
    ds = ds[rd["Dst"].notna().to_numpy()]
    ds = ds[~ds.index.duplicated(keep="last")]
    src_dst = ds.reindex(T).fillna("").to_numpy(dtype=object)
    fT = _avail_f107(pd.DatetimeIndex(rf["Date"]), fs).astype("datetime64[ns]")
    fsrc = pd.DataFrame({"T": fT, "s": rf["src"].astype(str).to_numpy(),
                         "fT": fT})[rf["F107"].notna().to_numpy()]
    m = pd.merge_asof(pd.DataFrame({"T": T.astype("datetime64[ns]")}), fsrc.sort_values("T"),
                      on="T", direction="backward")
    src_f107 = m["s"].fillna("").to_numpy(dtype=object)
    f107_T = pd.DatetimeIndex(m["fT"]).astype("datetime64[ns]")

    t_nrt = _first_nrt(rd, rf, fs)
    out = tab.copy()
    out["prelim"] = (T >= t_nrt) if t_nrt is not None else np.zeros(len(T), bool)
    out["src_dst_last"] = src_dst
    out["src_f107_last"] = src_f107
    out["f107_T"] = f107_T.to_numpy()
    out.index.name = "T"
    return out


def _first_nrt(raw_dst, raw_f107, fs=SETTINGS):
    """Availability time of the earliest near-real-time raw value (None if none)."""
    cand = []
    nd = raw_dst[~raw_dst["src"].isin(ARCHIVE_SOURCES) & raw_dst["Dst"].notna()]
    if len(nd):
        cand.append(_avail_dst(pd.Timestamp(nd["DateTime"].min()), fs))
    nf = raw_f107[~raw_f107["src"].isin(ARCHIVE_SOURCES) & raw_f107["F107"].notna()]
    if len(nf):
        cand.append(_avail_f107(pd.Timestamp(nf["Date"].min()), fs))
    return min(cand) if cand else None


# ─────────────────────────────────────────────────────────────────────────────
# Data sources (module level so tests can monkeypatch them)
# ─────────────────────────────────────────────────────────────────────────────
def _fetch_omni2(sdate, edate, local_dir=None) -> pd.DataFrame:
    """OMNI2 hourly ``DateTime, Dst, F107`` (streamed; see :func:`mltdm.io.omni2_hourly`)."""
    return mio.omni2_hourly(sdate, edate, cols=("Dst", "F107"), local_dir=local_dir)


def _fetch_kyoto_prov(sdate, edate) -> pd.DataFrame:
    """Kyoto provisional hourly ``DateTime, Dst``."""
    return mio.kyoto_dst_rt(sdate, edate,
                            base_url=mltdm.c_dat.get("kyoto_prov", KYOTO_PROV_URL))


def _fetch_kyoto_rt(sdate, edate) -> pd.DataFrame:
    """Kyoto real-time (quick-look) hourly ``DateTime, Dst``."""
    return mio.kyoto_dst_rt(sdate, edate)


def _fetch_f107_rt(sdate, edate) -> pd.DataFrame:
    """CelesTrak observed daily ``Date, F107`` (``F10.7_ADJ``, the OMNI2 quantity)."""
    return mio.f107_recent(sdate, edate)


def _utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None).as_unit("ns")


def _sleep(seconds: float) -> None:
    """time.sleep (module level so tests can monkeypatch it)."""
    time.sleep(seconds)


# ─────────────────────────────────────────────────────────────────────────────
# Raw-series assembly
# ─────────────────────────────────────────────────────────────────────────────
def _apply_source(cur: pd.DataFrame, new: pd.DataFrame, tcol: str, vcol: str,
                  src: str, lo=None, hi_auth=None) -> pd.DataFrame:
    """Merge the valid values ``new`` of source ``src`` into ``cur``.

    ``new`` is authoritative over [lo, last new time] (default lo = first new
    time): rows of ``cur`` inside that span are dropped and replaced by ``new``.
    Rows of ``cur`` outside it are kept.
    """
    new = new[[tcol, vcol]].dropna()
    if len(new) == 0:
        return cur
    new = new.drop_duplicates(tcol, keep="last").assign(src=src)
    new[vcol] = new[vcol].astype("float32")
    a = pd.Timestamp(new[tcol].min()) if lo is None else min(pd.Timestamp(lo), new[tcol].min())
    b = pd.Timestamp(new[tcol].max())
    keep = cur[(cur[tcol] < a) | (cur[tcol] > b)]
    out = pd.concat([keep, new], ignore_index=True) if len(keep) else new.reset_index(drop=True)
    return out.sort_values(tcol).reset_index(drop=True)


def _apply_omni2(cur: pd.DataFrame, new: pd.DataFrame, tcol: str, vcol: str, lo) -> pd.DataFrame:
    """Merge OMNI2 values year by year.

    Each year Y with valid values is authoritative over [max(Jan 1 of Y,
    ``lo``), its last valid value]. Years without values (file missing,
    404, not yet published) leave the stored rows of that year untouched.
    """
    new = new[[tcol, vcol]].dropna()
    if len(new) == 0:
        return cur
    years = pd.DatetimeIndex(new[tcol]).year
    for y in np.unique(years):
        a = max(pd.Timestamp(year=int(y), month=1, day=1), pd.Timestamp(lo))
        cur = _apply_source(cur, new[years == y], tcol, vcol, "omni2", lo=a)
    return cur


def _apply_months(cur: pd.DataFrame, new: pd.DataFrame, tcol: str, vcol: str,
                  src: str) -> pd.DataFrame:
    """Merge a monthly-file source (Kyoto) per contiguous run of returned months.

    Each run of consecutive months with valid values is authoritative over
    [its first, its last valid value]; stored rows in months that were not
    returned (403/404, not served any more) are kept.
    """
    new = new[[tcol, vcol]].dropna().sort_values(tcol)
    if len(new) == 0:
        return cur
    t = pd.DatetimeIndex(new[tcol])
    mi = np.asarray(t.year * 12 + t.month, dtype=np.int64)
    run = np.r_[0, np.cumsum(np.diff(mi) > 1)]
    for r in np.unique(run):
        cur = _apply_source(cur, new[run == r], tcol, vcol, src)
    return cur


def _last_of(cur, tcol, sources):
    x = cur.loc[cur["src"].isin(sources), tcol]
    return pd.Timestamp(x.max()) if len(x) else None


def _assemble(raw_dst, raw_f107, sdate, edate, omni_from, local_dir=None,
              omni_required=True, skip=(), status=None):
    """Update the raw series from all sources over [omni_from, edate].

    1. OMNI2 is streamed from ``omni_from`` to ``edate``; each year it
       returns is authoritative from Jan 1 (or ``omni_from``) to its last
       valid value (new values, revisions and replacements of
       near-real-time values). If the fetch fails: ``omni_required`` ->
       raise; else warn and keep the stored values (the near-real-time
       sources then fill the times after the last stored OMNI2 value).
    2. Kyoto provisional Dst fills the hours after the last OMNI2 Dst, then
       Kyoto real-time Dst the hours after the last OMNI2/provisional value;
       each run of returned months is authoritative over its span. CelesTrak
       F10.7 fills the days after the last OMNI2 F10.7 (authoritative over
       the span it returns). Older values beyond that (e.g. real-time months
       no longer served) are kept.

    Sources in ``skip`` are not fetched (their stored values are kept).
    ``status`` (dict), if given, receives per source ``{"ok": bool,
    "error": str or None}`` for every fetch attempted.
    """
    status = {} if status is None else status
    sdate, edate = pd.Timestamp(sdate), pd.Timestamp(edate)
    omni_from = max(pd.Timestamp(omni_from), sdate)
    rd = raw_dst.copy()
    rf = raw_f107.copy()

    if "omni2" not in skip:
        om = None
        try:
            om = _fetch_omni2(omni_from, edate, local_dir)
        except Exception as err:            # noqa: BLE001 - non-fatal in updates, recorded
            if omni_required:
                raise
            status["omni2"] = {"ok": False, "error": f"{type(err).__name__}: {err}"}
            warnings.warn(f"omni2: could not fetch {omni_from} .. {edate} ({err}); keeping the "
                          f"stored OMNI2 values and filling the times after them from the "
                          f"near-real-time sources (prelim)", stacklevel=3)
        if om is not None:
            status["omni2"] = {"ok": True, "error": None}
            om = om[(om["DateTime"] >= omni_from) & (om["DateTime"] <= edate)]
            od = om[["DateTime", "Dst"]]
            of = daily_from_hourly(pd.Series(om["F107"].to_numpy(),
                                             index=pd.DatetimeIndex(om["DateTime"])))
            of = pd.DataFrame({"Date": of.index.astype("datetime64[ns]"), "F107": of.to_numpy()})
            rd = _apply_omni2(rd, od, "DateTime", "Dst", omni_from)
            rf = _apply_omni2(rf, of, "Date", "F107", omni_from.normalize())

    # Dst tail: provisional, then real-time
    hour = pd.Timedelta(hours=1)
    now = _utcnow()
    for src, fetch, higher in (("kyoto_prov", _fetch_kyoto_prov, ("omni2",)),
                               ("kyoto_rt", _fetch_kyoto_rt, ("omni2", "kyoto_prov"))):
        if src in skip:
            continue
        last = _last_of(rd, "DateTime", higher)
        start = (last + hour) if last is not None else sdate
        if start > edate:
            continue
        new = _try_fetch(fetch, src, start, edate, status)
        if new is None:
            continue
        new = new[(new["DateTime"] >= start) & (new["DateTime"] <= edate)
                  & (new["DateTime"] + hour <= now)]          # completed hours only
        rd = _apply_months(rd, new, "DateTime", "Dst", src)

    # F10.7 tail: CelesTrak observed
    day = pd.Timedelta(days=1)
    last = _last_of(rf, "Date", ("omni2",))
    start = (last + day) if last is not None else sdate.normalize()
    if start <= edate and "celestrak" not in skip:
        new = _try_fetch(_fetch_f107_rt, "celestrak", start, edate, status)
        if new is not None:
            new = new[(new["Date"] >= start) & (new["Date"] <= edate)]
            rf = _apply_source(rf, new, "Date", "F107", "celestrak")

    rd = rd[(rd["DateTime"] >= sdate) & (rd["DateTime"] <= edate)]
    rf = rf[(rf["Date"] >= sdate.normalize()) & (rf["Date"] <= edate)]
    return _clean_raw(rd, "DateTime", "Dst"), _clean_raw(rf, "Date", "F107")


def _try_fetch(fetch, src, sdate, edate, status=None):
    """Call a near-real-time fetcher; on a network/server error warn and return None.

    A failing near-real-time source must not prevent building or updating the
    archive part of the store; the next update fills the gap. ``status``
    (dict), if given, receives ``status[src] = {"ok": ..., "error": ...}``.
    """
    try:
        out = fetch(sdate, edate)
    except (RuntimeError, OSError, ValueError, requests.exceptions.RequestException) as err:
        if status is not None:
            status[src] = {"ok": False, "error": f"{type(err).__name__}: {err}"}
        warnings.warn(f"{src}: could not fetch {sdate} .. {edate} ({err}); "
                      f"continuing without it", stacklevel=3)
        return None
    if status is not None:
        status[src] = {"ok": True, "error": None}
    return out


def _clean_raw(df, tcol, vcol):
    out = df[[tcol, vcol, "src"]].dropna(subset=[vcol]).sort_values(tcol).reset_index(drop=True)
    out[tcol] = out[tcol].astype("datetime64[ns]")
    out[vcol] = out[vcol].astype("float32")
    out["src"] = out["src"].astype(str).astype(object)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Diffs (for logging)
# ─────────────────────────────────────────────────────────────────────────────
def _diff_raw(old, new, tcol, vcol):
    """Counts: added / removed times, replaced (src changed), revised (same src, new value)."""
    m = old.merge(new, on=tcol, how="outer", suffixes=("_o", "_n"), indicator=True)
    both = m[m["_merge"] == "both"]
    rep = both["src_o"] != both["src_n"]
    rev = (~rep) & (both[f"{vcol}_o"] != both[f"{vcol}_n"])
    return {"added": int((m["_merge"] == "right_only").sum()),
            "removed": int((m["_merge"] == "left_only").sum()),
            "replaced": int(rep.sum()), "revised": int(rev.sum()),
            "replaced_from": {k: int(v) for k, v in both.loc[rep, "src_o"].value_counts().items()}}


def _diff_drivers(old, new):
    """Counts of driver rows added / removed / changed (values, prelim or sources)."""
    if old is None or len(old) == 0:
        return {"added": int(len(new)), "removed": 0, "changed": 0}
    oi, ni = old.index, new.index
    common = oi.intersection(ni)
    o = old.loc[common]
    n = new.loc[common]
    a = o[list(DRIVER_COLUMNS)].to_numpy()
    b = n[list(DRIVER_COLUMNS)].to_numpy()
    diff = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    ch = diff.any(axis=1)
    for c in ("prelim", "src_dst_last", "src_f107_last"):
        ch |= (o[c].to_numpy() != n[c].to_numpy())
    if "f107_T" in o.columns and "f107_T" in n.columns:
        x, y = o["f107_T"], n["f107_T"]
        ch |= ~((x == y) | (x.isna() & y.isna())).to_numpy()
    elif "f107_T" in n.columns:          # store written before f107_T existed
        ch |= True
    return {"added": int(len(ni.difference(oi))), "removed": int(len(oi.difference(ni))),
            "changed": int(ch.sum())}


def _no_counts(reason: str) -> dict:
    """update_feat result when nothing was done."""
    z = {"added": 0, "removed": 0, "replaced": 0, "revised": 0}
    return {"raw_dst": dict(z, replaced_from={}), "raw_f107": dict(z, replaced_from={}),
            "drivers": {"added": 0, "removed": 0, "changed": 0},
            "recompute": {"mode": "none", "from": None, "reason": reason}, "skipped": reason}


# ─────────────────────────────────────────────────────────────────────────────
# Driver recompute for updates: splice from the earliest changed raw value
# ─────────────────────────────────────────────────────────────────────────────
def _first_change(old, new, tcol, vcol):
    """Earliest time label whose raw value was added, removed, replaced or revised (None)."""
    m = old[[tcol, vcol, "src"]].merge(new[[tcol, vcol, "src"]], on=tcol, how="outer",
                                       suffixes=("_o", "_n"), indicator=True)
    if len(m) == 0:
        return None
    vo = m[f"{vcol}_o"].to_numpy(dtype=float)
    vn = m[f"{vcol}_n"].to_numpy(dtype=float)
    ch = ((m["_merge"] != "both").to_numpy()
          | (m["src_o"].astype(str).to_numpy() != m["src_n"].astype(str).to_numpy())
          | ~((vo == vn) | (np.isnan(vo) & np.isnan(vn))))
    return pd.Timestamp(m.loc[ch, tcol].min()) if ch.any() else None


def _driver_store_columns() -> list:
    return list(DRIVER_COLUMNS) + ["prelim", "src_dst_last", "src_f107_last", "f107_T"]


def _full_recompute_reason(drv0, meta0) -> str | None:
    """Why the stored drivers cannot be spliced (None: they can)."""
    if drv0 is None or len(drv0) == 0:
        return "no stored drivers"
    if list(drv0.columns) != _driver_store_columns():
        return "stored driver columns differ (store migration)"
    if meta0.get("feature_settings") != json.loads(json.dumps(asdict(SETTINGS))):
        return "feature settings differ from this version"
    if list(meta0.get("driver_columns") or []) != list(DRIVER_COLUMNS):
        return "driver columns in meta differ from this version"
    if list(meta0.get("archive_sources") or []) != list(ARCHIVE_SOURCES):
        return "archive sources differ from this version"
    return None


def _from_avail(raw, avail, t0):
    """Rows of the sorted raw frame with availability >= t0, plus the one before."""
    i = int(np.searchsorted(avail.to_numpy(), np.datetime64(t0, "ns"), side="left"))
    return raw.iloc[max(i - 1, 0):]


def _recompute_drivers(rd0, rf0, drv0, meta0, rd, rf, full: bool = False):
    """The ``drivers`` table for the updated raw series ``rd``/``rf``.

    Splice (default): ``T_c`` = min(availability of the earliest changed raw
    value, first stored row whose ``prelim`` flag disagrees with the full rule
    for the new raw series). Rows ``T < T_c`` are taken from ``drv0``
    unchanged; rows ``T >= T_c`` are recomputed from the raw values available
    from ``T_c - WARMUP`` on (plus the value just before), with ``prelim``
    from the earliest near-real-time value of the WHOLE raw series.

    Full recompute if ``full``, or :func:`_full_recompute_reason` gives one.

    Returns ``(drivers, info)``; ``info`` = {"mode": "full" | "splice" |
    "none", "from": str(T_c) or None, "reason": str or None}.
    """
    fs = SETTINGS
    reason = "full_recompute=True" if full else _full_recompute_reason(drv0, meta0)
    if reason:
        return drivers_from_raw(rd, rf), {"mode": "full", "from": None, "reason": reason}
    cand = []
    td = _first_change(rd0, rd, "DateTime", "Dst")
    if td is not None:
        cand.append(_avail_dst(td, fs))
    tf = _first_change(rf0, rf, "Date", "F107")
    if tf is not None:
        cand.append(_avail_f107(tf, fs))
    t_nrt = _first_nrt(rd, rf, fs)
    T0 = pd.DatetimeIndex(drv0.index)
    want = (T0 >= t_nrt) if t_nrt is not None else np.zeros(len(T0), bool)
    bad = np.flatnonzero(drv0["prelim"].to_numpy(dtype=bool) != np.asarray(want, dtype=bool))
    if len(bad):                          # cannot happen for a consistent store; defensive
        cand.append(T0[bad[0]])
    if not cand:
        return drv0, {"mode": "none", "from": None, "reason": "no raw value changed"}
    tc = pd.Timestamp(min(cand))
    if tc <= T0[0]:
        return drivers_from_raw(rd, rf), {"mode": "full", "from": str(tc),
                                          "reason": "change before the first stored row"}
    t0 = tc - WARMUP
    rdw = _from_avail(rd, _avail_dst(pd.DatetimeIndex(rd["DateTime"]), fs), t0)
    rfw = _from_avail(rf, _avail_f107(pd.DatetimeIndex(rf["Date"]), fs), t0)
    part = drivers_from_raw(rdw, rfw)
    part = part[part.index >= tc].copy()
    part["prelim"] = ((part.index >= t_nrt) if t_nrt is not None
                      else np.zeros(len(part), bool))
    keep = drv0[drv0.index < tc]
    drv = pd.concat([keep, part]) if len(part) else keep.copy()
    drv.index = pd.DatetimeIndex(drv.index).astype("datetime64[ns]")
    drv.index.name = "T"
    drv["prelim"] = drv["prelim"].astype(bool)
    for c in ("src_dst_last", "src_f107_last"):
        drv[c] = drv[c].astype(str).astype(object)
    drv["f107_T"] = pd.DatetimeIndex(drv["f107_T"]).astype("datetime64[ns]").to_numpy()
    return drv, {"mode": "splice", "from": str(tc), "reason": None}


# ─────────────────────────────────────────────────────────────────────────────
# HDF store: path, lock, read, write
# ─────────────────────────────────────────────────────────────────────────────
def store_path(path=None) -> Path:
    """The feature store: ``path`` or ``data_dir/apx_feat.hdf`` (mltdm.yaml ``apx_feat``)."""
    if path is not None:
        return Path(path)
    return Path(mltdm.c_dat["data_dir"]) / mltdm.c_dat.get("apx_feat", "apx_feat.hdf")


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("mltdm")
    except Exception:
        return getattr(mltdm, "__version__", "unknown")


def _lock_path(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".lock")


def _lock_stale(lock: Path) -> bool:
    try:
        age = time.time() - lock.stat().st_mtime
    except OSError:
        return False
    return age > LOCK_STALE.total_seconds()


def _acquire_lock(lock: Path) -> bool:
    """Create ``lock`` exclusively (True), or False if another process holds it.

    A lock older than :data:`LOCK_STALE` (a crashed process) is removed and
    taken over.
    """
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            pass
        except PermissionError:
            if not lock.exists():        # e.g. read-only folder: a real error
                raise
        else:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname(),
                                    "time": str(_utcnow())}))
            return True
        if not _lock_stale(lock):
            return False
        print(f"Removing stale lock {lock} (older than {LOCK_STALE})")
        try:
            os.remove(lock)
        except FileNotFoundError:
            pass
        except OSError:
            return False
    return False


def _release_lock(lock: Path) -> None:
    try:
        os.remove(lock)
    except OSError:
        pass


def _lock_owner(lock: Path) -> str:
    try:
        return lock.read_text()
    except OSError:
        return "?"


@contextlib.contextmanager
def _readable(path):
    """Turn a failure to read the HDF store into a clear RuntimeError."""
    try:
        yield
    except (FileNotFoundError, PermissionError):
        raise
    except Exception as err:            # noqa: BLE001 - PyTables / HDF5 / missing keys
        txt = str(err).strip()
        txt = txt.splitlines()[-1] if txt else ""          # HDF5 traces are long; full one chained
        raise RuntimeError(
            f"den_apx driver store {path} is unreadable ({type(err).__name__}: {txt}). "
            f"Restore {Path(path).name}.bak if present (setup(force=True) creates one) or run "
            f"build_feat() to rebuild the store.") from err


def _read_store(path):
    with _readable(path):
        with pd.HDFStore(path, mode="r") as st:
            rd = st["raw_dst"]
            rf = st["raw_f107"]
            drv = st["drivers"].set_index("T")
            meta = json.loads(st["meta"]["json"].iloc[0])
    for df, c in ((rd, "src"), (rf, "src")):
        df[c] = df[c].astype(str).astype(object)
    return rd, rf, drv, meta


def read_meta(path=None) -> dict:
    """The store's ``meta`` record (dict)."""
    path = store_path(path)
    with _readable(path):
        with pd.HDFStore(path, mode="r") as st:
            return json.loads(st["meta"]["json"].iloc[0])


def _clean_tmp(path: Path) -> None:
    """Remove ``<store>.*.tmp`` files older than :data:`TMP_MAX_AGE` (from crashed writes)."""
    cut = time.time() - TMP_MAX_AGE.total_seconds()
    for p in path.parent.glob(glob.escape(path.name) + ".*.tmp"):
        try:
            if p.stat().st_mtime < cut:
                p.unlink()
        except OSError:
            pass


def _replace(tmp, path: Path) -> None:
    """os.replace, retried on PermissionError (Windows: file open in another process)."""
    last = None
    for i in range(REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as err:
            last = err
            if i < REPLACE_TRIES - 1:
                _sleep(min(0.3 * (i + 1), 1.0))
    raise PermissionError(
        f"could not replace {path} ({REPLACE_TRIES} attempts): another process (another Python "
        f"session, an HDF viewer, ...) may have the file open. Close it and retry. "
        f"({last})") from last


def _write_store(path, raw_dst, raw_f107, drivers, meta):
    """Write all keys to a temporary file in the same folder, then replace ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _clean_tmp(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        kw = dict(format="table", complevel=_COMPLEVEL, complib="zlib")
        with pd.HDFStore(tmp, mode="w") as st:
            st.put("raw_dst", raw_dst.reset_index(drop=True), data_columns=["DateTime"],
                   min_itemsize={"src": _SRC_LEN}, **kw)
            st.put("raw_f107", raw_f107.reset_index(drop=True), data_columns=["Date"],
                   min_itemsize={"src": _SRC_LEN}, **kw)
            d = drivers.reset_index()
            st.put("drivers", d, data_columns=["T"],
                   min_itemsize={"src_dst_last": _SRC_LEN, "src_f107_last": _SRC_LEN}, **kw)
            txt = json.dumps(meta, default=str)
            if len(txt) > _META_LEN:
                raise ValueError("meta record too long")
            st.put("meta", pd.DataFrame({"json": [txt]}), min_itemsize={"json": _META_LEN}, **kw)
        with open(tmp, "rb+") as f:          # on disk before it replaces the store
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _write_meta_only(path, meta):
    """Replace only the ``meta`` record: copy the store to a temporary file in the
    same folder, rewrite ``meta`` there, then replace ``path`` atomically.

    Used by updates that changed no raw value (the data tables are copied
    byte for byte instead of being serialized again).
    """
    path = Path(path)
    _clean_tmp(path)
    txt = json.dumps(meta, default=str)
    if len(txt) > _META_LEN:
        raise ValueError("meta record too long")
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        shutil.copyfile(path, tmp)
        with pd.HDFStore(tmp, mode="a") as st:
            st.put("meta", pd.DataFrame({"json": [txt]}), format="table",
                   min_itemsize={"json": _META_LEN}, complevel=_COMPLEVEL, complib="zlib")
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _wait_for_lock(path: Path, lock: Path, existed: bool, what: str = "built") -> bool:
    """Acquire ``lock``, waiting up to :data:`LOCK_WAIT` for another process.

    Returns False (lock not held) if the store did not exist at the start
    (``existed`` False) and the other process created it meanwhile; raises
    TimeoutError after :data:`LOCK_WAIT`.
    """
    deadline = time.monotonic() + LOCK_WAIT.total_seconds()
    waited = False
    while not _acquire_lock(lock):
        if not existed and path.is_file():
            print(f"{path} was {what} by another process")
            return False
        if time.monotonic() > deadline:
            raise TimeoutError(f"{lock} is held by another process ({_lock_owner(lock)}) for more "
                               f"than {LOCK_WAIT}; remove it if that process is gone")
        if not waited:
            print(f"Waiting for another process to release {lock} ({_lock_owner(lock)})")
            waited = True
        _sleep(_LOCK_POLL_S)
    if waited and not existed and path.is_file():
        _release_lock(lock)
        print(f"{path} was {what} by another process")
        return False
    return True


def _md5(path, bufsize=1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def _check_store_file(path, name="the store") -> dict:
    """Check that ``path`` is a readable den_apx store; return its meta (RuntimeError if not)."""
    try:
        with pd.HDFStore(path, mode="r") as st:
            keys = {k.lstrip("/") for k in st.keys()}
            missing = {"raw_dst", "raw_f107", "drivers", "meta"} - keys
            if missing:
                raise ValueError(f"missing tables {sorted(missing)}")
            meta = json.loads(st["meta"]["json"].iloc[0])
            row = st.select("drivers", start=0, stop=1)
        cols = set(DRIVER_COLUMNS) | {"T", "prelim"}
        if not cols <= set(row.columns):
            raise ValueError(f"drivers table lacks {sorted(cols - set(row.columns))}")
        if not meta.get("coverage_end"):
            raise ValueError("meta has no coverage_end")
    except Exception as err:            # noqa: BLE001 - PyTables / HDF5 / JSON / checks above
        txt = (str(err).strip().splitlines() or [""])[-1]
        raise RuntimeError(f"{name} is not a valid den_apx driver store "
                           f"({type(err).__name__}: {txt})") from err
    return meta


def download_feat(path=None, force: bool = False) -> Path:
    """Download the prebuilt driver-feature store from the mltdm Zenodo record.

    The store is a separate file of the record (name: mltdm.yaml
    ``apx_feat``, default ``apx_feat.hdf``; the record also holds
    ``apx_model.tar.gz``). It is downloaded to a temporary file next to
    ``path``, checked against the record's md5 (when the Zenodo API
    answers), opened to check that it is a valid store, and then moved into
    place atomically while holding the store lock (``<store>.lock``; waits
    for another process holding it, up to :data:`LOCK_WAIT`). On any failure
    nothing is placed. The downloaded store ends where the published copy
    ends; :func:`update_feat` (run by :func:`load_feat` when needed) brings
    it up to date.

    Parameters
    ----------
    path : str or Path, optional
        Store file; default ``data_dir/apx_feat.hdf``.
    force : bool
        Download even if ``path`` exists; the existing store is first copied
        to ``<store>.bak``. Default: an existing store is kept (no download).

    Returns
    -------
    Path of the store.

    Raises
    ------
    FileNotFoundError
        The file is not in the Zenodo record (HTTP 404, e.g. not uploaded yet).
    RuntimeError
        md5 mismatch, an invalid file, or the Zenodo record could not be resolved.
    requests.exceptions.RequestException, OSError
        Network or disk errors.
    """
    path = store_path(path)
    name = mltdm.c_dat.get("apx_feat", "apx_feat.hdf")
    if path.is_file() and not force:
        print(f"Driver-feature store {path} exists; download_feat(force=True) replaces it.")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _lock_path(path)
    if not _wait_for_lock(path, lock, path.is_file(), what="created"):
        return path
    try:
        if path.is_file() and not force:            # created while we waited
            return path
        record = _zenodo.record_url()
        url = _zenodo.file_url(record, name)
        _clean_tmp(path)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.download.tmp")
        part = tmp.with_name(tmp.name + ".part")
        print(f"Downloading the den_apx driver-feature store {url}")
        try:
            try:
                mio.dl_file(url, tmp)
            except requests.exceptions.HTTPError as err:
                if _zenodo.is_404(err):
                    raise FileNotFoundError(
                        f"{name} is not in the Zenodo record {record} (HTTP 404; not uploaded "
                        f"yet?)") from err
                raise
            if not tmp.is_file():
                raise RuntimeError(f"download of {url} produced no file")
            md5 = _zenodo.zenodo_md5(record, name)
            if md5 is None:
                print("Zenodo md5 not available; checking that the file is a valid store.")
            else:
                got = _md5(tmp)
                if got != md5:
                    raise RuntimeError(f"md5 of the downloaded {name} ({got}) does not match "
                                       f"Zenodo ({md5}); the store was not installed")
                print("Download md5 matches the Zenodo record.")
            meta = _check_store_file(tmp, f"the downloaded {name}")
            if path.is_file():                      # force
                bak = path.with_name(path.name + ".bak")
                shutil.copy2(path, bak)
                print(f"Previous driver-feature store saved as {bak}")
            _replace(tmp, path)
        finally:
            for p in (tmp, part):
                try:
                    p.unlink()
                except OSError:
                    pass
        print(f"Installed the driver-feature store {path} (drivers T = {meta.get('coverage_start')} "
              f".. {meta.get('coverage_end')}, last OMNI2 Dst {meta.get('last_omni2_dst')}, "
              f"{meta.get('n_prelim')} prelim rows)")
        return path
    finally:
        _release_lock(lock)


def _meta(raw_dst, raw_f107, drivers, sdate, edate, old=None, counts=None):
    now = _utcnow()
    od = raw_dst.loc[raw_dst["src"] == "omni2", "DateTime"]
    of = raw_f107.loc[raw_f107["src"] == "omni2", "Date"]
    pr = drivers.index[drivers["prelim"].to_numpy()]
    meta = dict(old or {})
    meta.update({
        "build_time": (old or {}).get("build_time", str(now)),
        "update_time": str(now),
        "mltdm_version": _version(),
        "pandas_version": pd.__version__,
        "feature_settings": asdict(SETTINGS),
        "driver_columns": list(DRIVER_COLUMNS),
        "archive_sources": list(ARCHIVE_SOURCES),
        "sdate": str(_naive_utc(sdate)[0]),
        "edate": str(min(_naive_utc(edate)[0], now)),      # never in the future
        "coverage_start": str(drivers.index.min()) if len(drivers) else None,
        "coverage_end": str(drivers.index.max()) if len(drivers) else None,
        "prelim_start": str(pr.min()) if len(pr) else None,
        "last_omni2_dst": str(od.max()) if len(od) else None,
        "last_omni2_f107": str(of.max()) if len(of) else None,
        "last_dst": str(raw_dst["DateTime"].max()) if len(raw_dst) else None,
        "last_f107": str(raw_f107["Date"].max()) if len(raw_f107) else None,
        "n_dst_by_src": {k: int(v) for k, v in raw_dst["src"].value_counts().items()},
        "n_f107_by_src": {k: int(v) for k, v in raw_f107["src"].value_counts().items()},
        "n_drivers": int(len(drivers)),
        "n_prelim": int(len(pr)),
    })
    if counts is not None:
        meta["last_counts"] = counts
    return meta


def _fetch_meta(meta: dict, status: dict, edate, now) -> dict:
    """Record per-source fetch results in ``meta``.

    ``last_fetch[src] = {"time", "edate"}`` of the last successful fetch;
    ``omni2_ok`` (state of the last OMNI2 fetch attempt), ``last_omni2_fetch``
    (time of the last successful one) and ``last_omni2_error`` (time and
    message of the last failure, kept after later successes).
    """
    lf = dict(meta.get("last_fetch") or {})
    for src, st in status.items():
        if st["ok"]:
            lf[src] = {"time": str(now), "edate": str(edate)}
    meta["last_fetch"] = lf
    if "omni2" in status:
        meta["omni2_ok"] = bool(status["omni2"]["ok"])
        meta["last_omni2_attempt"] = {"time": str(now), "edate": str(edate)}
        if status["omni2"]["ok"]:
            meta["last_omni2_fetch"] = str(now)
        else:
            meta["last_omni2_error"] = f"{now}: {status['omni2']['error']}"[:500]
    meta.setdefault("omni2_ok", None)
    meta.setdefault("last_omni2_fetch", None)
    meta.setdefault("last_omni2_error", None)
    return meta


def _throttled(meta0: dict, src: str, interval: pd.Timedelta, edate, now) -> bool:
    """True if ``src`` was fetched successfully less than ``interval`` ago for this request.

    The earlier fetch counts only if its window reached what this request
    needs as of that fetch time (``fetch edate >= min(edate, fetch time)``),
    so a request beyond an earlier, shorter window is always fetched.
    """
    lf = (meta0.get("last_fetch") or {}).get(src)
    return _recent(lf, interval, edate, now)


def _recent(lf, interval, edate, now) -> bool:
    """``lf`` = {"time", "edate"} is less than ``interval`` old and its window reached
    min(``edate``, its time)."""
    if not lf:
        return False
    t, e = pd.Timestamp(lf["time"]), pd.Timestamp(lf["edate"])
    return (now - t) < interval and e >= min(pd.Timestamp(edate), t)


def _omni2_throttled(meta0: dict, edate, now) -> bool:
    """OMNI2 throttle: :data:`OMNI2_MIN_INTERVAL` after a successful fetch; after a
    failed one (meta ``omni2_ok`` False) a retry after :data:`OMNI2_RETRY_INTERVAL`."""
    if meta0.get("omni2_ok") is False:
        return _recent(meta0.get("last_omni2_attempt"), OMNI2_RETRY_INTERVAL, edate, now)
    return _throttled(meta0, "omni2", OMNI2_MIN_INTERVAL, edate, now)


# ─────────────────────────────────────────────────────────────────────────────
# Build, update, load
# ─────────────────────────────────────────────────────────────────────────────
def build_feat(sdate=DEFAULT_SDATE, edate=None, path=None, local_dir=None) -> Path:
    """Build the driver-feature store from scratch.

    Streams OMNI2 (Dst, F10.7) from ``sdate`` to ``edate``, fills the times
    after the last OMNI2 value from Kyoto provisional and real-time Dst and
    CelesTrak F10.7, computes the ``drivers`` table and writes the store
    atomically. An OMNI2 failure is fatal here (a store without OMNI2 is of
    no use); near-real-time source failures only warn.

    The build holds the lock file ``<store>.lock``. If another process holds
    it, the build waits (up to :data:`LOCK_WAIT`); if the store did not
    exist and the other process creates it meanwhile, that store is used.

    Parameters
    ----------
    sdate : str or datetime
        Start of the raw series (default 1995-01-01, as in REF training).
    edate : str or datetime, optional
        End (default: now, UTC). tz-aware times are converted to UTC;
        "now" / "today" are UTC.
    path : str or Path, optional
        Store file; default ``data_dir/apx_feat.hdf``.
    local_dir : str, optional
        Folder with omni2_YYYY.dat files, passed to :func:`mltdm.io.omni2_hourly`.

    Returns
    -------
    Path of the store.
    """
    path = store_path(path)
    sdate = _naive_utc(sdate)[0]
    edate = _utcnow() if edate is None else _naive_utc(edate)[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _lock_path(path)
    if not _wait_for_lock(path, lock, path.is_file(), what="built"):
        return path
    try:
        print(f"Building den_apx driver store {path} for {sdate} .. {edate}")
        status = {}
        rd, rf = _assemble(_empty_raw_dst(), _empty_raw_f107(), sdate, edate, sdate, local_dir,
                           omni_required=True, status=status)
        drv = drivers_from_raw(rd, rf)
        meta = _fetch_meta(_meta(rd, rf, drv, sdate, edate), status, edate, _utcnow())
        _write_store(path, rd, rf, drv, meta)
        _log_summary(meta)
        return path
    finally:
        _release_lock(lock)


def update_feat(edate=None, path=None, local_dir=None, force: bool = False,
                full_recompute: bool = False) -> dict:
    """Update the store: replace near-real-time values by archive data, extend to ``edate``.

    1. Load the store.
    2. Re-stream OMNI2 for every year from min(year of the earliest non-OMNI2
       raw value, year after the last OMNI2 value, year of ``edate`` - 1) to
       the year of ``edate``, and overwrite every raw value OMNI2 now
       provides, year by year (replacing near-real-time values and picking
       up OMNI2 revisions of its own quick-look values). Years OMNI2 does not
       return keep their stored values. If OMNI2 cannot be reached, a
       warning is issued and the update continues with the near-real-time
       sources after the last stored OMNI2 value (meta ``omni2_ok`` False;
       the next successful update replaces them).
    3. Fill and extend from Kyoto provisional / real-time Dst and CelesTrak
       F10.7 up to ``edate`` (default now).
    4. Splice the ``drivers`` table: stored rows before the availability
       time ``T_c`` of the earliest changed raw value are kept unchanged,
       rows from ``T_c`` on are recomputed from the raw data starting
       :data:`WARMUP` (365 days) before ``T_c`` (equal to a full recompute
       within float32 rounding, <= 1e-5; see the module docstring). A full
       recompute is done for a store without drivers, with different driver
       columns (migration) or settings, or with ``full_recompute=True``.
       The store is written atomically and what changed is logged. If no
       raw value changed, only the ``meta`` record (fetch times, ``edate``)
       is rewritten.

    Per-source throttle (unless ``force=True``): OMNI2 is re-streamed at
    most every :data:`OMNI2_MIN_INTERVAL` (6 h), or after
    :data:`OMNI2_RETRY_INTERVAL` (1 h) if the last OMNI2 fetch failed;
    Kyoto provisional Dst at most every :data:`KYOTO_PROV_MIN_INTERVAL`
    (6 h), CelesTrak at most every :data:`CELESTRAK_MIN_INTERVAL` (3 h);
    Kyoto real-time Dst on every update. A source is throttled only if its
    last fetch already covered this request's ``edate`` (as of that
    fetch); a skipped source keeps its stored values. ``force=True``
    fetches every source now.

    If another process holds the store lock ``<store>.lock`` (it is
    updating), nothing is done: a message is printed and the result has
    zero counts and ``"skipped"``.

    Parameters
    ----------
    edate : str or datetime, optional
        End (default now, UTC; tz-aware converted, "now"/"today" are UTC).
        The store is never truncated: an earlier ``edate`` than the stored
        one is raised to it.
    path, local_dir : as :func:`build_feat`.
    force : bool
        Fetch every source, ignoring the per-source throttle.
    full_recompute : bool
        Recompute the whole ``drivers`` table from the raw series instead of
        splicing (default False).

    Returns
    -------
    dict of counts: ``raw_dst`` / ``raw_f107`` (added, removed, replaced,
    revised, replaced_from) and ``drivers`` (added, removed, changed);
    ``recompute`` ({"mode": "splice" | "full" | "none", "from": first
    recomputed T or None, "reason": why full / none}); plus ``skipped``
    (reason) when nothing was done.
    """
    path = store_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run build_feat() first")
    lock = _lock_path(path)
    if not _acquire_lock(lock):
        print(f"{path} is being updated by another process ({_lock_owner(lock)}); "
              f"update skipped, using the store as it is")
        return _no_counts("locked by another process")
    try:
        return _update(path, edate, local_dir, force, full_recompute)
    finally:
        _release_lock(lock)


def _update(path, edate, local_dir, force, full_recompute=False):
    rd0, rf0, drv0, meta0 = _read_store(path)
    now = _utcnow()
    sdate = pd.Timestamp(meta0.get("sdate", DEFAULT_SDATE))
    edate = now if edate is None else _naive_utc(edate)[0]
    old_e = pd.Timestamp(meta0["edate"]) if meta0.get("edate") else edate
    edate = max(edate, old_e)                   # never truncate the store

    skip = set()
    if not force:
        if _omni2_throttled(meta0, edate, now):
            skip.add("omni2")
        if _throttled(meta0, "kyoto_prov", KYOTO_PROV_MIN_INTERVAL, edate, now):
            skip.add("kyoto_prov")
        if _throttled(meta0, "celestrak", CELESTRAK_MIN_INTERVAL, edate, now):
            skip.add("celestrak")

    years = [edate.year - 1]
    nd = rd0.loc[rd0["src"] != "omni2", "DateTime"]
    nf = rf0.loc[rf0["src"] != "omni2", "Date"]
    for x in (nd, nf):
        if len(x):
            years.append(pd.Timestamp(x.min()).year)
    for x, step in ((rd0.loc[rd0["src"] == "omni2", "DateTime"], pd.Timedelta(hours=1)),
                    (rf0.loc[rf0["src"] == "omni2", "Date"], pd.Timedelta(days=1))):
        years.append((pd.Timestamp(x.max()) + step).year if len(x) else sdate.year)
    omni_from = max(pd.Timestamp(year=min(years), month=1, day=1), sdate)
    om_txt = (f"OMNI2 from {omni_from.year}" if "omni2" not in skip
              else "OMNI2 skipped, fetched within "
                   f"{OMNI2_RETRY_INTERVAL if meta0.get('omni2_ok') is False else OMNI2_MIN_INTERVAL}")
    if "kyoto_prov" in skip:
        om_txt += f"; Kyoto provisional skipped, fetched within {KYOTO_PROV_MIN_INTERVAL}"
    if "celestrak" in skip:
        om_txt += f"; CelesTrak skipped, fetched within {CELESTRAK_MIN_INTERVAL}"
    print(f"Updating den_apx driver store {path} to {edate} ({om_txt})")

    status = {}
    rd, rf = _assemble(rd0, rf0, sdate, edate, omni_from, local_dir,
                       omni_required=False, skip=skip, status=status)
    drv, info = _recompute_drivers(rd0, rf0, drv0, meta0, rd, rf, full=full_recompute)
    counts = {"raw_dst": _diff_raw(rd0, rd, "DateTime", "Dst"),
              "raw_f107": _diff_raw(rf0, rf, "Date", "F107"),
              "drivers": _diff_drivers(drv0, drv),
              "recompute": info}
    meta = _meta(rd, rf, drv, sdate, edate, old=meta0, counts=counts)
    meta = _fetch_meta(meta, status, edate, now)
    if info["mode"] == "none":
        _write_meta_only(path, meta)            # raw and drivers unchanged
    else:
        _write_store(path, rd, rf, drv, meta)
    c = counts
    print(f"Dst values: {c['raw_dst']['added']} added, {c['raw_dst']['replaced']} replaced "
          f"{c['raw_dst']['replaced_from'] or ''}, {c['raw_dst']['revised']} revised, "
          f"{c['raw_dst']['removed']} removed")
    print(f"F10.7 values: {c['raw_f107']['added']} added, {c['raw_f107']['replaced']} replaced "
          f"{c['raw_f107']['replaced_from'] or ''}, {c['raw_f107']['revised']} revised, "
          f"{c['raw_f107']['removed']} removed")
    how = {"splice": f"recomputed from T = {info['from']}",
           "full": f"full recompute: {info['reason']}",
           "none": "no raw value changed, only meta rewritten"}[info["mode"]]
    print(f"Driver rows: {c['drivers']['added']} added, {c['drivers']['changed']} changed, "
          f"{c['drivers']['removed']} removed ({how})")
    _log_summary(meta)
    return counts


def _log_summary(meta):
    print(f"Drivers T = {meta['coverage_start']} .. {meta['coverage_end']} "
          f"({meta['n_drivers']} rows, {meta['n_prelim']} prelim); "
          f"last OMNI2 Dst {meta['last_omni2_dst']}, F10.7 {meta['last_omni2_f107']}"
          + ("" if meta.get("omni2_ok", True) is not False
             else f"; OMNI2 unavailable ({meta.get('last_omni2_error')})"))


def _needs_update(meta: dict, edate, now, key: str) -> bool:
    """load_feat: is an update worth trying for a request ending at ``edate``?

    Only if a newer driver row can exist (floor(min(edate, now), 'h') >
    coverage end), the last update was for a time more than
    :data:`UPDATE_MIN_INTERVAL` before min(edate, now), and the last failed
    attempt (this session) was more than :data:`UPDATE_MIN_INTERVAL` ago.
    """
    need = min(edate, now)
    cov_end = pd.Timestamp(meta["coverage_end"]) if meta.get("coverage_end") else None
    if cov_end is not None and need.floor("h") <= cov_end:
        return False
    last = [pd.Timestamp(meta[k]) for k in ("edate", "update_time") if meta.get(k)]
    if last and need <= min(last) + UPDATE_MIN_INTERVAL:
        return False
    failed = _last_failed_update.get(key)
    if failed is not None and now < failed + UPDATE_MIN_INTERVAL:
        return False
    return True


def load_feat(sdate, edate, update: bool = True, path=None, local_dir=None):
    """Driver rows for target times in [sdate, edate], building/updating the store if needed.

    Reads the ``drivers`` rows with ``T`` in [sdate - 48 h - 2 h, edate]
    (enough for any horizon up to 48 h and the 2 h staleness limit). If the
    store does not exist it is obtained, **also with** ``update=False``
    (which only prevents updating an existing store): first downloaded from
    the Zenodo record (:func:`download_feat`); if that fails (file not
    uploaded, offline, md5 mismatch, ...) the reason is printed and the
    store is built from the sources (:func:`build_feat`, 1995 to now,
    network access). A downloaded store is then updated as below. If
    ``update`` is True,
    a newer driver row can exist (floor(min(edate, now), 'h') > coverage
    end) and the store was last updated for a time more than
    :data:`UPDATE_MIN_INTERVAL` before min(edate, now), :func:`update_feat`
    is run first. If that update fails (network, file in use, ...), a
    warning is issued and the store is used as it is (the coverage checks
    downstream report what is missing); the next attempt waits
    :data:`UPDATE_MIN_INTERVAL`.

    Returns
    -------
    table : DataFrame indexed by ``T`` (datetime64[ns]): DRIVER_COLUMNS,
        ``prelim``, ``src_dst_last``, ``src_f107_last``, ``f107_T``
    report : dict with ``coverage_start``, ``coverage_end`` (whole store),
        ``n_rows``, ``n_prelim`` (in ``table``), ``prelim_start``,
        ``last_omni2_dst``, ``last_omni2_f107``, ``omni2_ok``,
        ``last_omni2_fetch``, ``last_omni2_error``, ``updated``,
        ``update_error`` (None or the message of a failed update), ``path``,
        ``downloaded`` (the store was downloaded by this call)
    """
    path = store_path(path)
    sdate = _naive_utc(sdate)[0]
    edate = _naive_utc(edate)[0]
    updated = False
    downloaded = False
    upd_err = None
    if not path.is_file():
        try:
            download_feat(path=path)
            downloaded = path.is_file()
        except Exception as err:            # noqa: BLE001 - fall back to building it
            print(f"den_apx: could not download the driver store ({type(err).__name__}: {err}); "
                  f"building it from OMNI2/Kyoto/CelesTrak instead.")
        if not path.is_file():
            build_feat(DEFAULT_SDATE, path=path, local_dir=local_dir)
            updated = True
    meta = read_meta(path)
    now = _utcnow()
    key = str(Path(path).resolve())
    if update and not updated and _needs_update(meta, edate, now, key):
        try:
            c = update_feat(path=path, local_dir=local_dir)
        except Exception as err:            # noqa: BLE001 - use the store as it is
            _last_failed_update[key] = now
            upd_err = f"{type(err).__name__}: {err}"
            warnings.warn(f"den_apx: updating the driver store {path} failed ({upd_err}); "
                          f"using the store as it is (next attempt in {UPDATE_MIN_INTERVAL})",
                          stacklevel=2)
        else:
            _last_failed_update.pop(key, None)
            updated = not c.get("skipped")
        meta = read_meta(path)

    lo = sdate - pd.Timedelta(hours=48) - pd.Timedelta(SETTINGS.max_staleness)
    where = f"T >= Timestamp('{lo}') & T <= Timestamp('{edate}')"
    with _readable(path):
        tab = pd.read_hdf(path, "drivers", where=where).set_index("T")
    tab.index = pd.DatetimeIndex(tab.index).astype("datetime64[ns]")
    tab = tab.sort_index()
    report = {"path": str(path), "updated": updated, "downloaded": downloaded,
              "coverage_start": meta.get("coverage_start"), "coverage_end": meta.get("coverage_end"),
              "n_rows": int(len(tab)), "n_prelim": int(tab["prelim"].sum()),
              "prelim_start": meta.get("prelim_start"),
              "last_omni2_dst": meta.get("last_omni2_dst"),
              "last_omni2_f107": meta.get("last_omni2_f107"),
              "omni2_ok": meta.get("omni2_ok"),
              "last_omni2_fetch": meta.get("last_omni2_fetch"),
              "last_omni2_error": meta.get("last_omni2_error"),
              "update_error": upd_err}
    return tab, report
