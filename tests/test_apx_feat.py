"""den_apx driver features and the feature store (plan 8.2, 8.3, 8.5).

Offline except ``test_features_for_vs_golden_local_omni2`` (slow), which reads
local OMNI2 files (D:/data/OMNI/YEARLY_1HOUR or $MLTDM_OMNI2_DIR).
"""
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mltdm.den_apx import apx_feat as af

OMNI2_DIR = Path(os.environ.get("MLTDM_OMNI2_DIR", "D:/data/OMNI/YEARLY_1HOUR"))
H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────
def golden_inputs(golden):
    dst = pd.Series(golden["dst_in"], index=pd.to_datetime(golden["dst_in_time"]))
    f107 = pd.Series(golden["f107_in"], index=pd.to_datetime(golden["f107_in_date"]))
    return dst, f107


def raw_frames(dst, f107, src="omni2"):
    rd = pd.DataFrame({"DateTime": dst.index, "Dst": dst.to_numpy(), "src": src}).dropna()
    rf = pd.DataFrame({"Date": f107.index, "F107": f107.to_numpy(), "src": src}).dropna()
    return af._clean_raw(rd, "DateTime", "Dst"), af._clean_raw(rf, "Date", "F107")


def assert_frames_equal(a, b):
    """Equal values (NaN == NaN), index and columns; string columns compared as str."""
    assert list(a.columns) == list(b.columns)
    assert a.index.equals(b.index)
    for c in a.columns:
        x, y = a[c], b[c]
        if x.dtype.kind == "f" or y.dtype.kind == "f":
            np.testing.assert_array_equal(x.to_numpy(float), y.to_numpy(float), err_msg=c)
        elif x.dtype.kind == "M" or y.dtype.kind == "M":
            np.testing.assert_array_equal(x.to_numpy("datetime64[ns]").view("i8"),
                                          y.to_numpy("datetime64[ns]").view("i8"), err_msg=c)
        else:
            assert (x.astype(str).to_numpy() == y.astype(str).to_numpy()).all(), c


# ─────────────────────────────────────────────────────────────────────────────
# 8.2 golden equivalence
# ─────────────────────────────────────────────────────────────────────────────
def test_settings_and_columns(golden):
    assert list(af.DRIVER_COLUMNS) == [str(c) for c in golden["drv_columns"]]
    assert list(af.FEATURE_COLUMNS) == [str(c) for c in golden["feature_columns"]]
    fs = af.FeatureSettings()
    assert fs.dst_lags_h == (1, 2, 3, 6, 9, 12, 18, 24, 36, 48)
    assert fs.f107_halflife == "13D" and fs.f107_measure_hour + fs.f107_latency_h == 22


def test_driver_table_golden_window(golden):
    dst, f107 = golden_inputs(golden)
    tab = af.build_driver_table(af.prepare_dst(dst), af.prepare_f107(f107))
    assert list(tab.columns) == [str(c) for c in golden["drv_columns"]]
    T = pd.to_datetime(golden["drv_T"])
    assert set(T).issubset(tab.index)
    w = tab.loc[T]
    assert (w.dtypes == np.float32).all()
    np.testing.assert_allclose(w.to_numpy(), golden["drv_values"], atol=1e-5, rtol=0)
    np.testing.assert_array_equal(np.isnan(w.to_numpy()), np.isnan(golden["drv_values"]))


def test_drivers_from_raw_equals_ref_table(golden):
    dst, f107 = golden_inputs(golden)
    drv = af.drivers_from_raw(*raw_frames(dst, f107))
    T = pd.to_datetime(golden["drv_T"])
    np.testing.assert_allclose(drv.loc[T, list(af.DRIVER_COLUMNS)].to_numpy(),
                               golden["drv_values"], atol=1e-5, rtol=0)
    assert not drv["prelim"].any()
    assert (drv["src_dst_last"] == "omni2").all()


def golden_points(golden):
    return (pd.to_datetime(golden["times"]), golden["lat"], golden["lon"])


def test_geo_time_features_golden(golden, golden_X):
    t, lat, lon = golden_points(golden)
    g = af.geo_time_features(pd.DataFrame({"DateTime": t, "lat": lat, "lon": lon}))
    for h in golden_X:
        np.testing.assert_allclose(g.to_numpy(), golden_X[h][list(af.GEO_TIME_COLUMNS)].to_numpy(),
                                   atol=1e-5, rtol=0)


def test_lon_0_360_equivalent(golden):
    t, lat, lon = golden_points(golden)
    dst, f107 = golden_inputs(golden)
    drv = af.drivers_from_raw(*raw_frames(dst, f107))
    tt = pd.date_range("2015-03-05", periods=len(lon), freq="7min")
    a = af.features_for(tt, lat, lon, 0, drv)
    b = af.features_for(tt, lat, np.mod(lon, 360.0), 0, drv)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-6)
    with pytest.raises(ValueError):
        af.features_for(tt[:1], 0.0, 361.0, 0, drv)
    with pytest.raises(ValueError):
        af.features_for(tt[:1], 91.0, 0.0, 0, drv)


@pytest.mark.slow
@pytest.mark.skipif(not OMNI2_DIR.is_dir(), reason=f"local OMNI2 files not found ({OMNI2_DIR})")
def test_features_for_vs_golden_local_omni2(golden, golden_X):
    """features_for on a table from local OMNI2 1995 .. 2025-06-01 (REF's span) = X_hHH."""
    om = af._fetch_omni2("1995-01-01", "2025-06-01", local_dir=str(OMNI2_DIR))
    dst = pd.Series(om["Dst"].to_numpy(), index=pd.DatetimeIndex(om["DateTime"]))
    f107 = af.daily_from_hourly(pd.Series(om["F107"].to_numpy(), index=pd.DatetimeIndex(om["DateTime"])))
    drv = af.drivers_from_raw(*raw_frames(dst, f107))
    t, lat, lon = golden_points(golden)
    for h, Xg in golden_X.items():
        X, pr = af.features_for(t, lat, lon, h, drv, return_prelim=True)
        assert list(X.columns) == list(Xg.columns)
        assert (X.dtypes == np.float32).all()
        np.testing.assert_allclose(X.to_numpy(), Xg.to_numpy(), atol=1e-5, rtol=0, err_msg=f"h{h}")
        assert not pr.any()


# ─────────────────────────────────────────────────────────────────────────────
# 8.3 causality
# ─────────────────────────────────────────────────────────────────────────────
def truncate_raw(rd, rf, issue):
    """Raw values available at or before ``issue``."""
    return (rd[rd["DateTime"] + H <= issue].reset_index(drop=True),
            rf[rf["Date"] + pd.Timedelta(hours=22) <= issue].reset_index(drop=True))


@pytest.mark.parametrize("tau", [0, 1, 3, 6, 24, 48])
def test_causality_truncated_table(golden, tau):
    dst, f107 = golden_inputs(golden)
    rd, rf = raw_frames(dst, f107)
    full = af.drivers_from_raw(rd, rf)
    rng = np.random.default_rng(tau)
    t0, t1 = pd.Timestamp("2015-01-15"), pd.Timestamp("2015-03-31 23:00")
    ts = t0 + pd.to_timedelta(rng.uniform(0, (t1 - t0).total_seconds(), 12), unit="s")
    ts = ts.append(pd.DatetimeIndex(["2015-03-10 07:30", "2015-03-12 21:59",
                                     "2015-03-12 22:00"]) + pd.Timedelta(hours=tau))
    for t in ts:
        part = af.drivers_from_raw(*truncate_raw(rd, rf, t - pd.Timedelta(hours=tau)))
        a = af.features_for([t], 10.0, 20.0, tau, full)
        b = af.features_for([t], 10.0, 20.0, tau, part)
        np.testing.assert_array_equal(a.to_numpy(), b.to_numpy(), err_msg=str(t))


def test_f107_available_at_22ut_and_dst_at_h_plus_1():
    hours = pd.date_range("2020-01-01", "2020-03-31 23:00", freq="h")
    dst = pd.Series(np.arange(len(hours)) % 50 - 25.0, index=hours)
    days = pd.date_range("2020-01-01", "2020-03-31", freq="D")
    f107 = pd.Series(70.0 + np.arange(len(days)), index=days)
    drv = af.drivers_from_raw(*raw_frames(dst, f107))
    d = pd.Timestamp("2020-03-10")
    x = af.features_for([d + pd.Timedelta("21:59:59"), d + pd.Timedelta(hours=22)], 0, 0, 0, drv)
    assert x["F107"].iloc[0] == f107[d - D]
    assert x["F107"].iloc[1] == f107[d]
    # Dst labelled H (start of hour) is first seen at H + 1 h
    h = pd.Timestamp("2020-03-10 05:00")
    x = af.features_for([h + pd.Timedelta("59min"), h + H], 0, 0, 0, drv)
    assert x["Dst"].iloc[0] == dst[h - H]
    assert x["Dst"].iloc[1] == dst[h]
    # horizon: at t with tau = 6 h, the drivers known at t - 6 h
    x6 = af.features_for([h + pd.Timedelta(hours=7)], 0, 0, 6, drv)
    assert x6["Dst"].iloc[0] == dst[h]


def test_staleness_gap_nan_and_check_coverage():
    hours = pd.date_range("2020-01-01", "2020-03-31 23:00", freq="h")
    dst = pd.Series(-10.0, index=hours)
    dst[(hours >= "2020-03-10 10:00") & (hours <= "2020-03-10 13:00")] = np.nan
    days = pd.date_range("2020-01-01", "2020-03-31", freq="D")
    drv = af.drivers_from_raw(*raw_frames(dst, pd.Series(100.0, index=days)))
    # last row before the gap: label 09:00 -> T = 10:00, usable until 12:00
    ok = pd.DatetimeIndex(["2020-03-10 12:00"])
    bad = pd.DatetimeIndex(["2020-03-10 12:30", "2020-03-10 14:00"])
    assert not af.features_for(ok, 0, 0, 0, drv)["Dst"].isna().any()
    assert af.features_for(bad, 0, 0, 0, drv)["Dst"].isna().all()
    assert not af.check_coverage(ok, 0, drv).any()
    with pytest.raises(ValueError, match="2020-03-10 12:30"):
        af.check_coverage(ok.append(bad), 0, drv)
    with pytest.warns(UserWarning):
        m = af.check_coverage(ok.append(bad), 0, drv, strict=False)
    assert m.tolist() == [False, True, True]
    # beyond coverage and at a horizon
    with pytest.raises(ValueError, match="horizon 6 h"):
        af.check_coverage(pd.DatetimeIndex(["2020-04-01 09:00"]), 6, drv)
    assert not af.check_coverage(pd.DatetimeIndex(["2020-04-01 06:00"]), 6, drv).any()


# ─────────────────────────────────────────────────────────────────────────────
# F10.7 age (f107_T)
# ─────────────────────────────────────────────────────────────────────────────
def _age_world(f107_end="2020-03-20", nrt_from="2020-03-15", f107_gap=None):
    """Hourly Dst to 2020-03-31 23:00; daily F10.7 ending at ``f107_end``.

    Raw values from ``nrt_from`` on (Dst and F10.7) are near-real-time
    (kyoto_rt / celestrak), unless ``nrt_from`` is None. ``f107_gap`` = (d0, d1)
    removes those F10.7 days (an archive gap).
    """
    hours = pd.date_range("2020-01-01", "2020-03-31 23:00", freq="h")
    dst = pd.Series(-10.0 - np.arange(len(hours)) % 7, index=hours)
    days = pd.date_range("2020-01-01", f107_end, freq="D")
    f107 = pd.Series(100.0 + np.arange(len(days)) % 5, index=days)
    if f107_gap is not None:
        f107 = f107[(f107.index < f107_gap[0]) | (f107.index > f107_gap[1])]
    rd, rf = raw_frames(dst, f107)
    if nrt_from is not None:
        rd.loc[rd["DateTime"] >= nrt_from, "src"] = "kyoto_rt"
        rf.loc[rf["Date"] >= nrt_from, "src"] = "celestrak"
    return af.drivers_from_raw(rd, rf), dst, f107


def test_f107_T_column_values():
    drv, dst, f107 = _age_world(nrt_from=None)
    assert drv["f107_T"].dtype == "datetime64[ns]"
    d = pd.Timestamp("2020-03-10")
    assert drv.loc[d + pd.Timedelta(hours=21), "f107_T"] == d - D + pd.Timedelta(hours=22)
    assert drv.loc[d + pd.Timedelta(hours=22), "f107_T"] == d + pd.Timedelta(hours=22)
    assert pd.isna(drv.loc[pd.Timestamp("2020-01-01 05:00"), "f107_T"])    # before the first F10.7
    # REF feature values unchanged by the extra column
    ref = af.build_driver_table(af.prepare_dst(dst), af.prepare_f107(f107))
    assert_frames_equal(drv[list(af.DRIVER_COLUMNS)], ref)
    # stalled source: the last value (2020-03-20) is carried in every later row
    assert (drv.loc["2020-03-25":, "f107_T"] == pd.Timestamp("2020-03-20 22:00")).all()
    age, pr = af.f107_age(pd.DatetimeIndex(["2020-03-25 22:00"]), 0, drv)
    assert age[0] == pd.Timedelta(days=5) and not pr[0]


def test_f107_stalled_source_raises_for_prelim_rows():
    drv, _, _ = _age_world()
    ok = pd.DatetimeIndex(["2020-03-23 21:00"])            # age 71 h < 72 h
    bad = pd.DatetimeIndex(["2020-03-23 23:00", "2020-03-28 12:00"])
    assert not af.check_coverage(ok, 0, drv).any()
    with pytest.raises(ValueError, match="F10.7 is stale"):
        af.check_coverage(ok.append(bad), 0, drv)
    with pytest.warns(UserWarning, match="F10.7 is stale"):
        m = af.check_coverage(ok.append(bad), 0, drv, strict=False)
    assert not m.any()                                      # stale F10.7 is not "missing"
    # the age is taken at the issue time t - tau
    assert not af.check_coverage(pd.DatetimeIndex(["2020-03-24 03:00"]), 6, drv).any()
    with pytest.raises(ValueError, match="horizon 6 h"):
        af.check_coverage(pd.DatetimeIndex(["2020-03-24 05:00"]), 6, drv)
    # the check can be disabled
    assert not af.check_coverage(bad, 0, drv, max_f107_age=None).any()


def test_f107_archive_gap_warns_only():
    drv, _, _ = _age_world(f107_end="2020-03-31", nrt_from=None,
                           f107_gap=("2020-03-10", "2020-03-14"))
    t = pd.DatetimeIndex(["2020-03-14 12:00"])              # last value 03-09 22:00 -> 4.6 d
    import warnings as _w
    with pytest.warns(UserWarning, match="historical"):
        m = af.check_coverage(t, 0, drv)                     # strict, but archive rows: no raise
    assert not m.any()
    with pytest.raises(ValueError, match="realtime=True"):     # explicit real-time request
        af.check_coverage(t, 0, drv, realtime=True)
    with _w.catch_warnings():
        _w.simplefilter("error")
        af.check_coverage(pd.DatetimeIndex(["2020-03-09 23:00"]), 0, drv)   # fresh: silent


def test_check_coverage_table_without_f107_T():
    drv, _, _ = _age_world(nrt_from=None)
    with pytest.warns(UserWarning, match="f107_T"):
        af.check_coverage(pd.DatetimeIndex(["2020-03-28 12:00"]), 0, drv.drop(columns="f107_T"))


# ─────────────────────────────────────────────────────────────────────────────
# 8.5 store: synthetic world with monkeypatched sources
# ─────────────────────────────────────────────────────────────────────────────
class World:
    """Synthetic truth plus per-source availability; the fetchers read from it."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.hours = pd.date_range("2018-01-01", "2021-03-31 23:00", freq="h")
        self.dst = pd.Series(np.round(np.cumsum(rng.normal(0, 3, len(self.hours))) % 120 - 80),
                             index=self.hours)
        self.days = pd.date_range("2018-01-01", "2021-03-31", freq="D")
        self.f107 = pd.Series(np.round(100 + 30 * np.sin(np.arange(len(self.days)) / 40)
                                       + rng.normal(0, 5, len(self.days)), 1), index=self.days)
        self.rt_offset = 3.0            # real-time values differ from final ones
        self.cel_offset = 0.5
        self.omni_end_dst = pd.Timestamp("2020-06-30 23:00")
        self.omni_end_f107 = pd.Timestamp("2020-06-29")
        self.prov_end = None            # no provisional data by default
        self.rt_start = pd.Timestamp("2018-01-01")
        self.rt_end = pd.Timestamp("2021-03-31 23:00")
        self.cel_end = pd.Timestamp("2021-03-31")
        self.revised = {}               # OMNI2 Dst revisions {time: value}
        self.missing_years = set()      # OMNI2 yearly files not available (404)
        self.rt_missing = set()         # Kyoto real-time months not available, "YYYY-MM"
        self.omni_down = False          # OMNI2 server unreachable
        self.calls = []

    def omni2(self, sdate, edate, local_dir=None):
        self.calls.append(("omni2", pd.Timestamp(sdate), pd.Timestamp(edate)))
        if self.omni_down:
            raise RuntimeError("Could not reach SPDF (simulated)")
        # yearly files: whole years are streamed, then clipped like omni2_hourly
        s, e = pd.Timestamp(sdate), pd.Timestamp(edate)
        h = self.hours[(self.hours >= s) & (self.hours <= e)]
        h = h[~h.year.isin(list(self.missing_years))]
        dst = self.dst.reindex(h).copy()
        for k, v in self.revised.items():
            if k in dst.index:
                dst[k] = v
        dst[h > self.omni_end_dst] = np.nan
        f = self.f107.reindex(h.normalize()).to_numpy().copy()
        f[h.normalize() > self.omni_end_f107] = np.nan
        return pd.DataFrame({"DateTime": h, "Dst": dst.to_numpy(), "F107": f})

    def prov(self, sdate, edate):
        self.calls.append(("prov", pd.Timestamp(sdate), pd.Timestamp(edate)))
        h = self.hours[(self.hours >= sdate) & (self.hours <= edate)]
        if self.prov_end is not None:
            h = h[h <= self.prov_end]
        else:
            h = h[:0]
        return pd.DataFrame({"DateTime": h, "Dst": self.dst.reindex(h).to_numpy()})

    def rt(self, sdate, edate):
        self.calls.append(("rt", pd.Timestamp(sdate), pd.Timestamp(edate)))
        h = self.hours[(self.hours >= max(pd.Timestamp(sdate), self.rt_start))
                       & (self.hours <= min(pd.Timestamp(edate), self.rt_end))]
        h = h[~h.strftime("%Y-%m").isin(list(self.rt_missing))]
        return pd.DataFrame({"DateTime": h, "Dst": self.dst.reindex(h).to_numpy() + self.rt_offset})

    def cel(self, sdate, edate):
        self.calls.append(("cel", pd.Timestamp(sdate), pd.Timestamp(edate)))
        d = self.days[(self.days >= sdate) & (self.days <= min(pd.Timestamp(edate), self.cel_end))]
        return pd.DataFrame({"Date": d, "F107": self.f107.reindex(d).to_numpy() + self.cel_offset,
                             "type": "OBS"})


@pytest.fixture
def world(monkeypatch):
    w = World()
    monkeypatch.setattr(af, "_fetch_omni2", w.omni2)
    monkeypatch.setattr(af, "_fetch_kyoto_prov", w.prov)
    monkeypatch.setattr(af, "_fetch_kyoto_rt", w.rt)
    monkeypatch.setattr(af, "_fetch_f107_rt", w.cel)
    monkeypatch.setattr(af, "_utcnow", lambda: pd.Timestamp("2021-06-01"))
    monkeypatch.setattr(af, "_last_failed_update", {})
    monkeypatch.setattr(af, "_sleep", lambda s: None)

    def store_404(path=None, force=False):              # the store is not on Zenodo
        w.calls.append(("download_feat", path))
        raise FileNotFoundError("apx_feat.hdf is not in the Zenodo record (HTTP 404; simulated)")
    monkeypatch.setattr(af, "download_feat", store_404)
    return w


@pytest.fixture
def real_throttles():
    assert af.OMNI2_MIN_INTERVAL == pd.Timedelta("6h") and af.OMNI2_RETRY_INTERVAL == H
    assert af.KYOTO_PROV_MIN_INTERVAL == pd.Timedelta("6h")
    assert af.CELESTRAK_MIN_INTERVAL == pd.Timedelta("3h")


SD = "2018-06-01"


def read(path):
    rd, rf, drv, meta = af._read_store(path)
    return rd, rf, drv, meta


SPLICE_TOL = 1e-5


def assert_drivers_close(a, b, tol=SPLICE_TOL):
    """Driver tables: same index, columns, NaN pattern, flags, sources and f107_T;
    float columns equal within ``tol`` (spliced rows: EWMA warm-up of WARMUP days)."""
    assert list(a.columns) == list(b.columns)
    assert a.index.equals(b.index)
    fc = [c for c in a.columns if a[c].dtype.kind == "f"]
    x, y = a[fc].to_numpy(float), b[fc].to_numpy(float)
    np.testing.assert_array_equal(np.isnan(x), np.isnan(y))
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)
    assert_frames_equal(a.drop(columns=fc), b.drop(columns=fc))


def assert_stores_equal(p1, p2, tol=SPLICE_TOL):
    """Raw tables identical; drivers equal within ``tol`` (``tol=0``: identical).

    An update splices the drivers (rows from the first changed raw value on
    are recomputed with a 365-day warm-up), so its float columns may differ
    from a single build by float32 rounding of the 13-day F10.7 EWMA (<= 1e-5).
    """
    a, b = read(p1), read(p2)
    assert_frames_equal(a[0], b[0])
    assert_frames_equal(a[1], b[1])
    if tol == 0:
        assert_frames_equal(a[2], b[2])
    else:
        assert_drivers_close(a[2], b[2], tol)


def test_build(world, tmp_path):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-31 23:00", path=p)
    rd, rf, drv, meta = read(p)
    assert rd["DateTime"].min() == pd.Timestamp(SD)
    assert rd["DateTime"].max() == pd.Timestamp("2020-12-31 23:00")
    assert set(rd["src"]) == {"omni2", "kyoto_rt"}
    assert rd.loc[rd["src"] == "omni2", "DateTime"].max() == world.omni_end_dst
    assert rd.loc[rd["src"] == "kyoto_rt", "DateTime"].min() == world.omni_end_dst + H
    assert rf.loc[rf["src"] == "celestrak", "Date"].min() == world.omni_end_f107 + D
    assert list(drv.columns) == list(af.DRIVER_COLUMNS) + ["prelim", "src_dst_last", "src_f107_last",
                                                    "f107_T"]
    assert drv["f107_T"].dtype == "datetime64[ns]"
    assert drv.index.dtype == "datetime64[ns]"
    # prelim from the first near-real-time value: F10.7 2020-06-30 available 22:00
    t_nrt = min(world.omni_end_dst + 2 * H, world.omni_end_f107 + D + pd.Timedelta(hours=22))
    assert drv.index[drv["prelim"]].min() == t_nrt
    assert not drv.loc[drv.index < t_nrt, "prelim"].any() and drv.loc[drv.index >= t_nrt, "prelim"].all()
    assert meta["last_omni2_dst"] == str(world.omni_end_dst)
    assert meta["last_omni2_f107"] == str(world.omni_end_f107)
    assert meta["n_prelim"] == int(drv["prelim"].sum())
    assert meta["feature_settings"]["f107_halflife"] == "13D"
    # drivers identical to the ported REF table on the same raw series
    ref = af.build_driver_table(
        af.prepare_dst(pd.Series(rd["Dst"].to_numpy(), index=pd.DatetimeIndex(rd["DateTime"]))),
        af.prepare_f107(pd.Series(rf["F107"].to_numpy(), index=pd.DatetimeIndex(rf["Date"]))))
    assert_frames_equal(drv[list(af.DRIVER_COLUMNS)], ref)
    # no temporary files left
    assert sorted(x.name for x in tmp_path.iterdir()) == ["s.hdf"]


def test_build_with_provisional(world, tmp_path):
    world.prov_end = pd.Timestamp("2020-09-30 23:00")
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-31 23:00", path=p)
    rd, rf, drv, meta = read(p)
    s = rd.set_index("DateTime")["src"]
    assert s[world.omni_end_dst] == "omni2"
    assert s[world.omni_end_dst + H] == "kyoto_prov"
    assert s[world.prov_end] == "kyoto_prov" and s[world.prov_end + H] == "kyoto_rt"
    # provisional is archive quality: first prelim Dst is the first real-time value
    # (F10.7 from CelesTrak starts earlier)
    assert drv.loc[world.prov_end + H, "src_dst_last"] == "kyoto_prov"
    assert drv.loc[world.prov_end + 2 * H, "src_dst_last"] == "kyoto_rt"


@pytest.mark.parametrize("t1", ["2020-03-15 12:00", "2020-10-15 06:00"])
def test_build_then_update_equals_single_build(world, tmp_path, t1):
    world.prov_end = pd.Timestamp("2020-08-31 23:00")
    t2 = "2021-02-28 23:00"
    p1, p2 = tmp_path / "a.hdf", tmp_path / "b.hdf"
    af.build_feat(SD, t1, path=p1)
    counts = af.update_feat(t2, path=p1)
    af.build_feat(SD, t2, path=p2)
    assert_stores_equal(p1, p2)
    assert counts["drivers"]["added"] > 0
    # a second update changes nothing
    c2 = af.update_feat(t2, path=p1)
    assert c2["raw_dst"] == {"added": 0, "removed": 0, "replaced": 0, "revised": 0, "replaced_from": {}}
    assert c2["drivers"] == {"added": 0, "removed": 0, "changed": 0}
    assert_stores_equal(p1, p2)


def test_update_replaces_prelim_and_picks_up_revisions(world, tmp_path, monkeypatch):
    p, pref = tmp_path / "s.hdf", tmp_path / "ref.hdf"
    t2 = "2020-12-31 23:00"
    af.build_feat(SD, t2, path=p)
    rd0, rf0, drv0, _ = read(p)
    n_rt_jul_oct = int(((rd0["src"] == "kyoto_rt") & (rd0["DateTime"] <= "2020-10-31 23:00")).sum())
    assert n_rt_jul_oct == 4 * 31 * 24 - 24       # Jul..Oct 2020
    assert drv0.loc["2020-08-01", "prelim"].all()

    # archive data arrive for Jul..Oct, and OMNI2 revises a value from March
    world.omni_end_dst = pd.Timestamp("2020-10-31 23:00")
    world.omni_end_f107 = pd.Timestamp("2020-10-31")
    trev = pd.Timestamp("2020-03-15 12:00")
    world.revised = {trev: world.dst[trev] + 7.0}
    world.calls.clear()
    set_now(monkeypatch, pd.Timestamp("2021-06-01") + af.OMNI2_MIN_INTERVAL)   # past the throttle
    counts = af.update_feat(t2, path=p)
    assert ("omni2", pd.Timestamp("2019-01-01"), pd.Timestamp(t2)) in world.calls

    rd, rf, drv, meta = read(p)
    s = rd.set_index("DateTime")
    assert (s.loc[:"2020-10-31 23:00", "src"] == "omni2").all()
    assert (s.loc["2020-11-01":, "src"] == "kyoto_rt").all()
    assert s.loc[trev, "Dst"] == world.dst[trev] + 7.0
    c = counts["raw_dst"]
    assert c["replaced"] == n_rt_jul_oct and c["replaced_from"] == {"kyoto_rt": n_rt_jul_oct}
    assert c["revised"] == 1 and c["added"] == 0
    assert counts["raw_f107"]["replaced"] == (world.omni_end_f107 - pd.Timestamp("2020-06-29")).days
    # prelim now starts at the first real-time Dst (label 2020-11-01 00:00, available 01:00)
    assert drv.index[drv["prelim"]].min() == pd.Timestamp("2020-11-01 01:00")
    assert not drv.loc["2020-08-01", "prelim"].any()
    assert meta["last_omni2_dst"] == "2020-10-31 23:00:00"
    # identical to a build from the final data
    af.build_feat(SD, t2, path=pref)
    assert_stores_equal(p, pref)


def test_update_extends_old_store(world, tmp_path):
    """A store whose raw data are all OMNI2 and end long before edate is extended."""
    world.omni_end_dst = pd.Timestamp("2021-03-31 23:00")
    world.omni_end_f107 = pd.Timestamp("2021-03-31")
    p, pref = tmp_path / "s.hdf", tmp_path / "ref.hdf"
    af.build_feat(SD, "2018-12-31 23:00", path=p)
    af.update_feat("2021-03-31 23:00", path=p)
    af.build_feat(SD, "2021-03-31 23:00", path=pref)
    assert_stores_equal(p, pref)


def test_atomic_write_failure_keeps_old_store(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-10-31 23:00", path=p)
    before = read(p)
    orig = pd.HDFStore.put

    def failing_put(self, key, value, *a, **k):
        if key == "drivers":
            raise OSError("disk full (simulated)")
        return orig(self, key, value, *a, **k)

    monkeypatch.setattr(pd.HDFStore, "put", failing_put)
    with pytest.raises(OSError, match="simulated"):
        af.update_feat("2020-12-31 23:00", path=p)
    monkeypatch.setattr(pd.HDFStore, "put", orig)
    after = read(p)
    for x, y in zip(before[:3], after[:3]):
        assert_frames_equal(x, y)
    assert before[3] == after[3]
    assert sorted(x.name for x in tmp_path.iterdir()) == ["s.hdf"]

    # failure at the final replace also leaves the old file
    def bad_replace(a, b):
        raise OSError("replace failed (simulated)")

    monkeypatch.setattr(af.os, "replace", bad_replace)
    with pytest.raises(OSError, match="replace failed"):
        af.update_feat("2020-12-31 23:00", path=p)
    assert read(p)[3] == before[3]
    assert sorted(x.name for x in tmp_path.iterdir()) == ["s.hdf"]


def test_update_missing_store(tmp_path):
    with pytest.raises(FileNotFoundError):
        af.update_feat(path=tmp_path / "none.hdf")


# ─────────────────────────────────────────────────────────────────────────────
# load_feat
# ─────────────────────────────────────────────────────────────────────────────
def test_load_feat_where_range_and_report(world, tmp_path):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-31 23:00", path=p)
    s, e = pd.Timestamp("2020-05-10 06:00"), pd.Timestamp("2020-05-12 18:00")
    tab, rep = af.load_feat(s, e, path=p)
    assert tab.index.min() == s - pd.Timedelta(hours=50)
    assert tab.index.max() == e
    assert tab.index.dtype == "datetime64[ns]" and tab.index.is_monotonic_increasing
    assert rep["updated"] is False and rep["n_prelim"] == 0
    assert rep["coverage_end"] == "2021-01-01 00:00:00"
    assert rep["last_omni2_dst"] == str(world.omni_end_dst)
    # features from the loaded rows equal those from the full table, at every horizon
    _, _, full, _ = read(p)
    tt = pd.date_range(s, e, freq="37min")
    for h in (0, 6, 48):
        a, pa = af.features_for(tt, 30.0, 200.0, h, tab, return_prelim=True)
        b = af.features_for(tt, 30.0, 200.0, h, full)
        np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
        assert not pa.any()
    tab2, rep2 = af.load_feat("2020-12-01", "2020-12-02", path=p)
    assert rep2["n_prelim"] == len(tab2) > 0
    _, pr = af.features_for(["2020-12-01 12:00"], 0, 0, 0, tab2, return_prelim=True)
    assert pr.tolist() == [True]


def test_load_feat_builds_and_auto_updates(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    monkeypatch.setattr(af, "_utcnow", lambda: pd.Timestamp("2020-10-01 00:00"))
    monkeypatch.setattr(af, "DEFAULT_SDATE", SD)
    tab, rep = af.load_feat("2020-09-01", "2020-09-30", path=p)        # store missing -> build
    assert p.is_file() and rep["updated"] is True
    assert rep["coverage_end"] == "2020-10-01 00:00:00"
    # within coverage: no update
    _, rep = af.load_feat("2020-09-01", "2020-09-30", path=p)
    assert rep["updated"] is False
    # later: edate beyond coverage -> update first
    monkeypatch.setattr(af, "_utcnow", lambda: pd.Timestamp("2020-11-15 06:30"))
    tab, rep = af.load_feat("2020-11-10", "2020-11-16", path=p)
    assert rep["updated"] is True
    assert rep["coverage_end"] == "2020-11-15 06:00:00"   # completed hours only
    assert tab.index.max() == pd.Timestamp("2020-11-15 06:00")
    # immediately again (within UPDATE_MIN_INTERVAL): no second update
    _, rep = af.load_feat("2020-11-10", "2020-11-16", path=p)
    assert rep["updated"] is False
    _, rep = af.load_feat("2020-11-10", "2020-11-16", update=False, path=p)
    assert rep["updated"] is False


def test_nrt_source_failure_is_not_fatal(world, tmp_path, monkeypatch):
    def down(sdate, edate):
        raise RuntimeError("Could not reach server (simulated)")

    monkeypatch.setattr(af, "_fetch_kyoto_rt", down)
    monkeypatch.setattr(af, "_fetch_f107_rt", down)
    p = tmp_path / "s.hdf"
    with pytest.warns(UserWarning, match="simulated"):
        af.build_feat(SD, "2020-12-31 23:00", path=p)
    rd, rf, drv, meta = read(p)
    assert set(rd["src"]) == {"omni2"} and set(rf["src"]) == {"omni2"}
    assert meta["n_prelim"] == 0
    # sources back: the next update fills the tail
    monkeypatch.setattr(af, "_fetch_kyoto_rt", world.rt)
    monkeypatch.setattr(af, "_fetch_f107_rt", world.cel)
    af.update_feat("2020-12-31 23:00", path=p)
    af.build_feat(SD, "2020-12-31 23:00", path=tmp_path / "ref.hdf")
    assert_stores_equal(p, tmp_path / "ref.hdf")


def test_update_with_earlier_edate_does_not_truncate(world, tmp_path):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-31 23:00", path=p)
    before = read(p)
    c = af.update_feat("2020-08-01", path=p)
    assert c["raw_dst"]["removed"] == 0 and c["drivers"]["removed"] == 0
    for x, y in zip(before[:3], read(p)[:3]):
        assert_frames_equal(x, y)


# ─────────────────────────────────────────────────────────────────────────────
# robustness: source failures, no silent data loss
# ─────────────────────────────────────────────────────────────────────────────
def set_now(monkeypatch, t):
    monkeypatch.setattr(af, "_utcnow", lambda: pd.Timestamp(t))


def test_omni2_failure_during_update_is_not_fatal(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-31 23:00", path=p)
    rd0, rf0, _, meta0 = read(p)
    assert meta0["omni2_ok"] is True and meta0["last_omni2_fetch"] is not None
    world.omni_down = True
    with pytest.warns(UserWarning, match="omni2.*simulated"):
        af.update_feat("2021-02-28 23:00", path=p)
    rd, rf, drv, meta = read(p)
    # OMNI2 values kept, store extended from the near-real-time sources
    o0 = rd0[rd0["src"] == "omni2"].reset_index(drop=True)
    assert_frames_equal(rd[rd["src"] == "omni2"].reset_index(drop=True), o0)
    assert rd["DateTime"].max() == pd.Timestamp("2021-02-28 23:00")
    assert (rd.loc[rd["DateTime"] > world.omni_end_dst, "src"] == "kyoto_rt").all()
    assert rf["Date"].max() == pd.Timestamp("2021-02-28")
    assert meta["omni2_ok"] is False and "simulated" in meta["last_omni2_error"]
    assert meta["last_omni2_fetch"] == meta0["last_omni2_fetch"]
    _, rep = af.load_feat("2021-01-01", "2021-01-02", update=False, path=p)
    assert rep["omni2_ok"] is False and "simulated" in rep["last_omni2_error"]
    # OMNI2 back with more data: prelim values replaced, = a build from the final data
    # (the failed fetch is retried after OMNI2_RETRY_INTERVAL)
    set_now(monkeypatch, pd.Timestamp("2021-06-01") + af.OMNI2_RETRY_INTERVAL)
    world.omni_down = False
    world.omni_end_dst = pd.Timestamp("2020-10-31 23:00")
    world.omni_end_f107 = pd.Timestamp("2020-10-31")
    af.update_feat("2021-02-28 23:00", path=p)
    assert read(p)[3]["omni2_ok"] is True
    af.build_feat(SD, "2021-02-28 23:00", path=tmp_path / "ref.hdf")
    assert_stores_equal(p, tmp_path / "ref.hdf")


def test_omni2_failure_in_build_raises(world, tmp_path):
    world.omni_down = True
    with pytest.raises(RuntimeError, match="simulated"):
        af.build_feat(SD, "2020-12-31 23:00", path=tmp_path / "s.hdf")
    assert sorted(x.name for x in tmp_path.iterdir()) == []         # no store, no lock


def test_missing_omni2_year_keeps_rows(world, tmp_path):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-31 23:00", path=p)
    rd0, rf0, _, _ = read(p)
    world.missing_years = {2019}
    trev = pd.Timestamp("2020-03-15 12:00")
    world.revised = {trev: world.dst[trev] + 7.0}
    world.calls.clear()
    c = af.update_feat("2020-12-31 23:00", path=p, force=True)
    assert world.calls[0][:2] == ("omni2", pd.Timestamp("2019-01-01"))
    rd, rf, _, _ = read(p)
    y0 = rd0[rd0["DateTime"].dt.year == 2019].reset_index(drop=True)
    assert len(y0) == 8760
    assert_frames_equal(rd[rd["DateTime"].dt.year == 2019].reset_index(drop=True), y0)
    assert_frames_equal(rf[rf["Date"].dt.year == 2019].reset_index(drop=True),
                        rf0[rf0["Date"].dt.year == 2019].reset_index(drop=True))
    assert c["raw_dst"]["removed"] == 0 and c["raw_f107"]["removed"] == 0
    assert c["raw_dst"]["revised"] == 1                             # 2020 still applied
    assert rd.set_index("DateTime").loc[trev, "Dst"] == world.dst[trev] + 7.0


def test_missing_kyoto_month_keeps_rows(world, tmp_path):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-31 23:00", path=p)
    rd0 = read(p)[0].set_index("DateTime")
    world.rt_missing = {"2020-09"}
    world.rt_offset = 5.0                                           # real-time values revised
    c = af.update_feat("2020-12-31 23:00", path=p)
    rd = read(p)[0].set_index("DateTime")
    assert c["raw_dst"]["removed"] == 0
    sep = rd0.loc["2020-09"]
    assert len(sep) == 30 * 24 and (sep["src"] == "kyoto_rt").all()
    assert (rd.loc["2020-09", "Dst"] == sep["Dst"]).all()          # kept
    t = pd.Timestamp("2020-10-05 03:00")
    assert rd.loc[t, "Dst"] == world.dst[t] + 5.0                   # other months revised
    t = pd.Timestamp("2020-08-05 03:00")
    assert rd.loc[t, "Dst"] == world.dst[t] + 5.0


def test_kyoto_rt_last_two_months_keeps_older(world, tmp_path):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-31 23:00", path=p)
    rd0 = read(p)[0].set_index("DateTime")
    world.rt_start = pd.Timestamp("2020-11-01")
    world.rt_offset = 5.0
    c = af.update_feat("2020-12-31 23:00", path=p)
    rd = read(p)[0].set_index("DateTime")
    assert c["raw_dst"]["removed"] == 0
    assert (rd.loc["2020-07":"2020-10", "Dst"] == rd0.loc["2020-07":"2020-10", "Dst"]).all()
    t = pd.Timestamp("2020-12-05 03:00")
    assert rd.loc[t, "Dst"] == world.dst[t] + 5.0


# ─────────────────────────────────────────────────────────────────────────────
# robustness: store writes, lock, reads
# ─────────────────────────────────────────────────────────────────────────────
def test_replace_permission_error_retried(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    orig = os.replace
    n = {"fail": 3, "calls": 0}
    sleeps = []

    def flaky(a, b):
        n["calls"] += 1
        if n["calls"] <= n["fail"]:
            raise PermissionError("in use (simulated)")
        return orig(a, b)

    monkeypatch.setattr(af.os, "replace", flaky)
    monkeypatch.setattr(af, "_sleep", sleeps.append)
    af.build_feat(SD, "2020-10-31 23:00", path=p)
    assert p.is_file() and n["calls"] == 4 and len(sleeps) == 3
    assert all(0.3 <= s <= 1.0 for s in sleeps)
    # always failing: a clear error after REPLACE_TRIES attempts, old store and no tmp left
    before = read(p)[3]
    n.update(fail=10 ** 6, calls=0)
    with pytest.raises(PermissionError, match="another process"):
        af.update_feat("2020-12-31 23:00", path=p)
    assert n["calls"] == af.REPLACE_TRIES
    assert read(p)[3] == before
    assert sorted(x.name for x in tmp_path.iterdir()) == ["s.hdf"]


def test_load_feat_update_failure_uses_store(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-31 23:00", path=p)
    meta0 = read(p)[3]
    # 1) the update raises (any exception)
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise ConnectionError("network down (simulated)")

    monkeypatch.setattr(af, "update_feat", boom)
    with pytest.warns(UserWarning, match="failed.*simulated"):
        tab, rep = af.load_feat("2020-12-30", "2021-01-05", path=p)
    assert rep["updated"] is False and "simulated" in rep["update_error"]
    assert tab.index.max() == pd.Timestamp(meta0["coverage_end"])
    # within UPDATE_MIN_INTERVAL of the failure: no new attempt
    _, rep = af.load_feat("2020-12-30", "2021-01-05", path=p)
    assert len(calls) == 1 and rep["update_error"] is None
    set_now(monkeypatch, pd.Timestamp("2021-06-01") + af.UPDATE_MIN_INTERVAL + H)
    with pytest.warns(UserWarning, match="failed"):
        af.load_feat("2020-12-30", "2021-01-05", path=p)
    assert len(calls) == 2
    # 2) a real update whose os.replace keeps failing (file in use)
    monkeypatch.undo()
    w = World()
    for name, f in (("_fetch_omni2", w.omni2), ("_fetch_kyoto_prov", w.prov),
                    ("_fetch_kyoto_rt", w.rt), ("_fetch_f107_rt", w.cel)):
        monkeypatch.setattr(af, name, f)
    set_now(monkeypatch, "2021-06-01")
    monkeypatch.setattr(af, "_last_failed_update", {})
    monkeypatch.setattr(af, "_sleep", lambda s: None)

    def locked(a, b):
        raise PermissionError("in use (simulated)")

    monkeypatch.setattr(af.os, "replace", locked)
    with pytest.warns(UserWarning, match="PermissionError"):
        tab, rep = af.load_feat("2020-12-30", "2021-01-05", path=p)
    assert tab.index.max() == pd.Timestamp(meta0["coverage_end"])
    assert read(p)[3] == meta0
    assert sorted(x.name for x in tmp_path.iterdir()) == ["s.hdf"]


def test_lock_held_update_skipped(world, tmp_path):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-10-31 23:00", path=p)
    before = read(p)[3]
    lock = af._lock_path(p)
    lock.write_text("other process")
    world.calls.clear()
    c = af.update_feat("2020-12-31 23:00", path=p)
    assert c["skipped"] and c["drivers"] == {"added": 0, "removed": 0, "changed": 0}
    assert world.calls == [] and read(p)[3] == before and lock.is_file()
    tab, rep = af.load_feat("2020-10-30", "2020-12-31", path=p)    # beyond coverage
    assert rep["updated"] is False and rep["update_error"] is None
    assert tab.index.max() == pd.Timestamp(before["coverage_end"])
    lock.unlink()


def test_stale_lock_ignored(world, tmp_path):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-10-31 23:00", path=p)
    lock = af._lock_path(p)
    lock.write_text("crashed process")
    old = time.time() - af.LOCK_STALE.total_seconds() - 60
    os.utime(lock, (old, old))
    c = af.update_feat("2020-12-31 23:00", path=p)
    assert "skipped" not in c and c["drivers"]["added"] > 0
    assert not lock.exists()


def test_build_waits_for_lock(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    ref = tmp_path / "ref.hdf"
    af.build_feat(SD, "2020-10-31 23:00", path=ref)
    lock = af._lock_path(p)
    lock.write_text("other process building")
    world.calls.clear()

    def other_finishes(s):                  # the other process writes the store meanwhile
        ref.replace(p)

    monkeypatch.setattr(af, "_sleep", other_finishes)
    assert af.build_feat(SD, "2020-10-31 23:00", path=p) == p
    assert world.calls == [] and p.is_file() and lock.is_file()
    # the lock is never released: give up after LOCK_WAIT, leave the other lock alone
    monkeypatch.setattr(af, "_sleep", lambda s: None)
    monkeypatch.setattr(af, "LOCK_WAIT", pd.Timedelta("-1s"))
    lock2 = af._lock_path(tmp_path / "x.hdf")
    lock2.write_text("other process")
    with pytest.raises(TimeoutError, match="held by another process"):
        af.build_feat(SD, "2020-10-31 23:00", path=tmp_path / "x.hdf")
    assert lock2.is_file() and not (tmp_path / "x.hdf").exists()


def test_stale_tmp_cleanup(world, tmp_path):
    p = tmp_path / "s.hdf"
    old_tmp, new_tmp = tmp_path / "s.hdf.abc.tmp", tmp_path / "s.hdf.def.tmp"
    other = tmp_path / "t.hdf.abc.tmp"
    for f in (old_tmp, new_tmp, other):
        f.write_bytes(b"x")
    old = time.time() - 2 * 3600
    for f in (old_tmp, other):
        os.utime(f, (old, old))
    af.build_feat(SD, "2020-10-31 23:00", path=p)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["s.hdf", "s.hdf.def.tmp",
                                                           "t.hdf.abc.tmp"]


def test_corrupt_store_clear_error(world, tmp_path):
    p = tmp_path / "s.hdf"
    p.write_bytes(b"not an HDF5 file" * 100)
    for f in (lambda: af.read_meta(p), lambda: af.update_feat(path=p),
              lambda: af.load_feat("2020-01-01", "2020-01-02", update=False, path=p)):
        with pytest.raises(RuntimeError, match=r"(?s)unreadable.*s\.hdf\.bak if present "
                                               r"\(setup\(force=True\) creates one\) or run "
                                               r"build_feat\(\)") as ei:
            f()
        assert ei.value.__cause__ is not None


# ─────────────────────────────────────────────────────────────────────────────
# update frequency and times
# ─────────────────────────────────────────────────────────────────────────────
def test_future_edate_clamped_then_auto_update(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    set_now(monkeypatch, "2020-10-01 00:00")
    af.build_feat(SD, "2020-10-02 12:00", path=p)                  # edate in the future
    assert read(p)[3]["edate"] == "2020-10-01 00:00:00"
    set_now(monkeypatch, "2020-10-01 03:30")
    tab, rep = af.load_feat("2020-09-30", "2020-10-01 03:30", path=p)
    assert rep["updated"] is True and rep["coverage_end"] == "2020-10-01 03:00:00"


def test_no_update_when_no_newer_hour(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    set_now(monkeypatch, "2020-10-01 00:20")
    af.build_feat(SD, path=p)
    assert read(p)[3]["coverage_end"] == "2020-10-01 00:00:00"
    calls = []
    orig = af.update_feat
    monkeypatch.setattr(af, "update_feat", lambda *a, **k: calls.append(1) or orig(*a, **k))
    set_now(monkeypatch, "2020-10-01 00:55")                        # > 10 min, same hour
    _, rep = af.load_feat("2020-09-30", "now", path=p)
    assert calls == [] and rep["updated"] is False
    set_now(monkeypatch, "2020-10-01 01:05")
    _, rep = af.load_feat("2020-09-30", "now", path=p)
    assert calls == [1] and rep["coverage_end"] == "2020-10-01 01:00:00"


def srcs(world):
    return [c[0] for c in world.calls]


def test_per_source_throttle_and_force(world, tmp_path, monkeypatch, real_throttles):
    p = tmp_path / "s.hdf"
    t0 = pd.Timestamp("2020-10-01 00:00")
    set_now(monkeypatch, t0)
    af.build_feat(SD, path=p)                                       # has prelim rows
    lf = read(p)[3]["last_fetch"]
    assert set(lf) == {"omni2", "kyoto_prov", "kyoto_rt", "celestrak"}   # prov: empty, ok
    world.calls.clear()
    set_now(monkeypatch, t0 + H)
    af.update_feat(path=p)
    # prelim rows do not exempt OMNI2 from its 6 h throttle; Kyoto prov 6 h, CelesTrak 3 h
    assert srcs(world) == ["rt"]
    world.calls.clear()
    set_now(monkeypatch, t0 + 4 * H)
    af.update_feat(path=p)
    assert srcs(world) == ["rt", "cel"]
    world.calls.clear()
    set_now(monkeypatch, t0 + 5 * H)
    af.update_feat(path=p, force=True)
    assert srcs(world) == ["omni2", "prov", "rt", "cel"]
    world.calls.clear()
    set_now(monkeypatch, t0 + 11 * H + pd.Timedelta("1min"))      # > 6 h after the forced fetch
    af.update_feat(path=p)
    assert srcs(world) == ["omni2", "prov", "rt", "cel"]


def test_omni2_retry_after_failure(world, tmp_path, monkeypatch, real_throttles):
    p = tmp_path / "s.hdf"
    t0 = pd.Timestamp("2020-10-01 00:00")
    set_now(monkeypatch, t0)
    af.build_feat(SD, path=p)
    world.omni_down = True
    set_now(monkeypatch, t0 + 7 * H)
    with pytest.warns(UserWarning, match="omni2.*simulated"):
        af.update_feat(path=p)
    assert read(p)[3]["omni2_ok"] is False
    world.calls.clear()
    set_now(monkeypatch, t0 + 7 * H + pd.Timedelta("30min"))        # within the 1 h retry interval
    af.update_feat(path=p)
    assert "omni2" not in srcs(world) and "rt" in srcs(world)
    world.omni_down = False
    world.calls.clear()
    set_now(monkeypatch, t0 + 8 * H + pd.Timedelta("1min"))         # retry (< 6 h after success)
    af.update_feat(path=p)
    assert "omni2" in srcs(world) and read(p)[3]["omni2_ok"] is True
    world.calls.clear()
    set_now(monkeypatch, t0 + 9 * H + pd.Timedelta("2min"))         # ok again: 6 h throttle
    af.update_feat(path=p)
    assert "omni2" not in srcs(world)


def test_omni2_throttle_without_prelim(world, tmp_path, monkeypatch, real_throttles):
    world.omni_end_dst = pd.Timestamp("2021-03-31 23:00")
    world.omni_end_f107 = pd.Timestamp("2021-03-31")
    p = tmp_path / "s.hdf"
    t0 = pd.Timestamp("2020-10-01 00:00")
    set_now(monkeypatch, t0)
    af.build_feat(SD, path=p)
    assert read(p)[3]["n_prelim"] == 0
    world.calls.clear()
    set_now(monkeypatch, t0 + H)
    af.update_feat(path=p)
    assert "omni2" not in srcs(world) and "rt" in srcs(world)
    world.calls.clear()
    set_now(monkeypatch, t0 + 7 * H)
    af.update_feat(path=p)
    assert "omni2" in srcs(world)
    world.calls.clear()
    set_now(monkeypatch, t0 + 8 * H)
    af.update_feat(path=p, force=True)
    assert "omni2" in srcs(world)


def test_tz_aware_and_now_edates(world, tmp_path, monkeypatch):
    p, ref = tmp_path / "s.hdf", tmp_path / "ref.hdf"
    af.build_feat(SD, pd.Timestamp("2020-10-31 23:00", tz="UTC"), path=p)
    af.build_feat(SD, "2020-10-31 23:00", path=ref)
    assert_stores_equal(p, ref)
    set_now(monkeypatch, "2021-01-01 00:00")
    af.update_feat(edate=pd.Timestamp("2020-12-31 19:00", tz="US/Eastern"), path=p)
    af.update_feat(edate=pd.Timestamp("2021-01-01 00:00", tz="UTC"), path=ref)
    assert_stores_equal(p, ref)
    assert read(p)[3]["edate"] == "2021-01-01 00:00:00"
    # "now" / "today" are UTC
    assert af._naive_utc("now")[0] == pd.Timestamp("2021-01-01 00:00")
    set_now(monkeypatch, "2021-01-01 05:30")
    assert af._naive_utc(["Today", "NOW"]).tolist() == [pd.Timestamp("2021-01-01"),
                                                         pd.Timestamp("2021-01-01 05:30")]


# ─────────────────────────────────────────────────────────────────────────────
# splice-based driver recompute in update_feat
# ─────────────────────────────────────────────────────────────────────────────
def check_splice(p, drv0, counts):
    """The updated drivers equal a full recompute (1e-5) and, for T < T_c, the stored rows
    bit for bit (which also equal the full recompute exactly)."""
    assert counts["recompute"]["mode"] == "splice", counts["recompute"]
    rd, rf, drv, meta = read(p)
    full = af.drivers_from_raw(rd, rf)
    assert_drivers_close(drv, full)
    tc = pd.Timestamp(counts["recompute"]["from"])
    old = drv0[drv0.index < tc]
    assert len(old) > 0
    assert_frames_equal(drv[drv.index < tc], old)
    assert_frames_equal(full[full.index < tc], old)
    t_nrt = af._first_nrt(rd, rf)
    want = (drv.index >= t_nrt) if t_nrt is not None else np.zeros(len(drv), bool)
    assert (drv["prelim"].to_numpy() == want).all()
    assert meta["n_prelim"] == int(drv["prelim"].sum())
    return tc, drv, full


def test_splice_prelim_replacement(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    t2 = "2020-12-31 23:00"
    af.build_feat(SD, t2, path=p)
    drv0 = read(p)[2]
    world.omni_end_dst = pd.Timestamp("2020-10-31 23:00")
    world.omni_end_f107 = pd.Timestamp("2020-10-31")
    set_now(monkeypatch, pd.Timestamp("2021-06-01") + af.OMNI2_MIN_INTERVAL)
    c = af.update_feat(t2, path=p)
    tc, drv, _ = check_splice(p, drv0, c)
    # first replaced value: CelesTrak F10.7 of 2020-06-30 (available 22:00)
    assert tc == pd.Timestamp("2020-06-30 22:00")
    assert drv.index[drv["prelim"]].min() == pd.Timestamp("2020-11-01 01:00")
    assert c["raw_dst"]["replaced"] > 0


def test_splice_kyoto_rt_append(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-15 23:00", path=p)
    drv0 = read(p)[2]
    c = af.update_feat("2020-12-31 23:00", path=p)
    tc, drv, _ = check_splice(p, drv0, c)
    assert tc == pd.Timestamp("2020-12-16 01:00")              # first new Dst hour + 1 h
    assert c["raw_dst"]["added"] == 16 * 24 and c["raw_dst"]["replaced"] == 0
    assert c["drivers"]["changed"] == 0 and c["drivers"]["added"] == 16 * 24
    assert_frames_equal(drv.loc[drv0.index], drv0)            # every stored row untouched


def test_splice_omni2_revision_deep_in_previous_year(world, tmp_path, monkeypatch):
    world.omni_end_dst = pd.Timestamp("2021-03-31 23:00")
    world.omni_end_f107 = pd.Timestamp("2021-03-31")
    p, pfull = tmp_path / "s.hdf", tmp_path / "full.hdf"
    t2 = "2021-03-31 23:00"
    af.build_feat(SD, t2, path=p)
    af.build_feat(SD, t2, path=pfull)
    drv0 = read(p)[2]
    trev = pd.Timestamp("2020-02-10 05:00")
    world.revised = {trev: world.dst[trev] + 9.0}
    set_now(monkeypatch, pd.Timestamp("2021-06-01") + af.OMNI2_MIN_INTERVAL)
    c = af.update_feat(t2, path=p)
    assert c["raw_dst"]["revised"] == 1
    tc, drv, full = check_splice(p, drv0, c)
    assert tc == trev + H
    assert tc - af.WARMUP > pd.Timestamp(SD)                  # a real splice, not all rows
    # the same update with full_recompute=True: identical to drivers_from_raw
    c2 = af.update_feat(t2, path=pfull, full_recompute=True)
    assert c2["recompute"]["mode"] == "full" and c2["recompute"]["reason"] == "full_recompute=True"
    assert_frames_equal(read(pfull)[2], full)
    assert_stores_equal(p, pfull)                              # spliced vs full: within 1e-5
    # the revised hour changes the rows from it on
    assert drv.loc[tc, "Dst"] == world.dst[trev] + 9.0 and drv0.loc[tc, "Dst"] == world.dst[trev]


def test_splice_warmup_needed(world, tmp_path, monkeypatch):
    """With a short warm-up the F10.7 EWMA differs from a full recompute: WARMUP matters."""
    world.omni_end_dst = pd.Timestamp("2021-03-31 23:00")
    world.omni_end_f107 = pd.Timestamp("2021-03-31")
    p = tmp_path / "s.hdf"
    t2 = "2021-03-31 23:00"
    af.build_feat(SD, t2, path=p)
    trev = pd.Timestamp("2020-02-10 05:00")
    world.revised = {trev: world.dst[trev] + 9.0}
    set_now(monkeypatch, pd.Timestamp("2021-06-01") + af.OMNI2_MIN_INTERVAL)
    monkeypatch.setattr(af, "WARMUP", pd.Timedelta("20D"))
    af.update_feat(t2, path=p)
    rd, rf, drv, _ = read(p)
    full = af.drivers_from_raw(rd, rf)
    d = np.abs(drv["F107_ewm13D"].to_numpy(float) - full["F107_ewm13D"].to_numpy(float))
    assert np.nanmax(d) > 1e-3


def test_update_migration_full_recompute(world, tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-10-31 23:00", path=p)
    rd, rf, drv, meta = read(p)
    af._write_store(p, rd, rf, drv.drop(columns="f107_T"), meta)     # store from an older mltdm
    c = af.update_feat("2020-12-31 23:00", path=p)
    assert c["recompute"]["mode"] == "full" and "migration" in c["recompute"]["reason"]
    rd, rf, drv, meta = read(p)
    assert_frames_equal(drv, af.drivers_from_raw(rd, rf))
    # settings recorded in meta differ -> full
    meta["feature_settings"] = dict(meta["feature_settings"], f107_halflife="27D")
    af._write_store(p, rd, rf, drv, meta)
    c = af.update_feat("2021-01-31 23:00", path=p)
    assert c["recompute"]["mode"] == "full" and "settings" in c["recompute"]["reason"]
    assert read(p)[3]["feature_settings"]["f107_halflife"] == "13D"


def test_update_no_change_rewrites_meta_only(world, tmp_path, monkeypatch, real_throttles):
    p = tmp_path / "s.hdf"
    t0 = pd.Timestamp("2020-10-01 00:20")
    set_now(monkeypatch, t0)
    af.build_feat(SD, path=p)
    before = read(p)

    def no_full_write(*a, **k):
        raise AssertionError("the data tables must not be rewritten")
    monkeypatch.setattr(af, "_write_store", no_full_write)
    set_now(monkeypatch, t0 + pd.Timedelta("30min"))               # same hour: nothing new
    world.calls.clear()
    c = af.update_feat(path=p)
    assert srcs(world) == ["rt"]
    assert c["recompute"]["mode"] == "none"
    assert c["drivers"] == {"added": 0, "removed": 0, "changed": 0}
    after = read(p)
    for x, y in zip(before[:3], after[:3]):
        assert_frames_equal(x, y)
    m0, m1 = before[3], after[3]
    assert m1["update_time"] == str(t0 + pd.Timedelta("30min")) != m0["update_time"]
    assert m1["last_fetch"]["kyoto_rt"]["time"] == str(t0 + pd.Timedelta("30min"))
    assert m1["last_fetch"]["omni2"] == m0["last_fetch"]["omni2"]       # throttle bookkeeping
    assert m1["last_counts"]["recompute"]["mode"] == "none"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["s.hdf"]
    # the throttle still works from the rewritten meta
    world.calls.clear()
    set_now(monkeypatch, t0 + H)
    monkeypatch.undo()
    for name, f in (("_fetch_omni2", world.omni2), ("_fetch_kyoto_prov", world.prov),
                    ("_fetch_kyoto_rt", world.rt), ("_fetch_f107_rt", world.cel)):
        monkeypatch.setattr(af, name, f)
    set_now(monkeypatch, t0 + 2 * H)
    af.update_feat(path=p)
    assert srcs(world) == ["rt"]


def test_splice_repairs_inconsistent_prelim(world, tmp_path):
    p = tmp_path / "s.hdf"
    af.build_feat(SD, "2020-12-31 23:00", path=p)
    rd, rf, drv, meta = read(p)
    tbad = pd.Timestamp("2020-02-01 05:00")
    drv.loc[tbad, "prelim"] = True                         # not what the rule gives
    af._write_store(p, rd, rf, drv, meta)
    c = af.update_feat("2020-12-31 23:00", path=p)
    assert c["recompute"] == {"mode": "splice", "from": str(tbad), "reason": None}
    rd, rf, drv1, _ = read(p)
    assert_drivers_close(drv1, af.drivers_from_raw(rd, rf))
    assert not drv1.loc[tbad, "prelim"]


# ─────────────────────────────────────────────────────────────────────────────
# download_feat (the store as a separate Zenodo file; offline, faked)
# ─────────────────────────────────────────────────────────────────────────────
REAL_DOWNLOAD_FEAT = af.download_feat


def _http_404():
    import requests
    r = requests.Response()
    r.status_code = 404
    return requests.exceptions.HTTPError("404 Client Error", response=r)


@pytest.fixture
def zen(world, tmp_path, monkeypatch):
    """Real download_feat with a fake Zenodo record serving a store built in the world."""
    import hashlib

    import mltdm
    monkeypatch.setattr(af, "download_feat", REAL_DOWNLOAD_FEAT)
    monkeypatch.setitem(mltdm.c_dat, "zenodo", "https://zenodo.org/records/123/")
    monkeypatch.setitem(mltdm.c_dat, "apx_feat", "apx_feat.hdf")
    src_dir = tmp_path / "zenodo"
    src_dir.mkdir()
    z = type("Z", (), {})()
    z.src = src_dir / "apx_feat.hdf"
    af.build_feat(SD, "2020-10-31 23:00", path=z.src)
    z.urls = []
    z.world = world
    z.md5 = hashlib.md5(z.src.read_bytes()).hexdigest()
    z.serve = z.src

    def fake_dl(url, filename):
        z.urls.append(url)
        part = Path(str(filename) + ".part")             # as mltdm.io.dl_file: .part + rename
        shutil.copy(z.serve, part)
        os.replace(part, filename)
    monkeypatch.setattr(af.mio, "dl_file", fake_dl)
    monkeypatch.setattr(af._zenodo, "zenodo_md5", lambda rec, name: z.md5)
    world.calls.clear()
    return z


def test_download_feat_success(zen, tmp_path, capsys):
    d = tmp_path / "data"
    p = d / "s.hdf"
    assert af.download_feat(path=p) == p
    assert zen.urls == ["https://zenodo.org/records/123/files/apx_feat.hdf"]
    assert p.read_bytes() == zen.src.read_bytes()
    assert sorted(x.name for x in d.iterdir()) == ["s.hdf"]          # no tmp, part or lock
    out = capsys.readouterr().out
    assert "md5 matches" in out and "Installed the driver-feature store" in out
    # existing store, not force: no download
    af.download_feat(path=p)
    assert len(zen.urls) == 1
    # force: download again, the old store backed up
    p.write_bytes(b"local store")
    af.download_feat(path=p, force=True)
    assert p.read_bytes() == zen.src.read_bytes()
    assert (d / "s.hdf.bak").read_bytes() == b"local store"


def test_download_feat_md5_mismatch_places_nothing(zen, tmp_path):
    d = tmp_path / "data"
    zen.md5 = "0" * 32
    with pytest.raises(RuntimeError, match="md5"):
        af.download_feat(path=d / "s.hdf")
    assert sorted(x.name for x in d.iterdir()) == []
    # force over an existing store: the store is untouched, no .bak written
    (d / "s.hdf").write_bytes(b"local store")
    with pytest.raises(RuntimeError, match="md5"):
        af.download_feat(path=d / "s.hdf", force=True)
    assert sorted(x.name for x in d.iterdir()) == ["s.hdf"]
    assert (d / "s.hdf").read_bytes() == b"local store"


def test_download_feat_invalid_file_places_nothing(zen, tmp_path, monkeypatch):
    d = tmp_path / "data"
    bad = tmp_path / "bad.hdf"
    bad.write_bytes(b"<html>not a store</html>")
    zen.serve = bad
    monkeypatch.setattr(af._zenodo, "zenodo_md5", lambda rec, name: None)    # API unreachable
    with pytest.raises(RuntimeError, match="not a valid den_apx driver store"):
        af.download_feat(path=d / "s.hdf")
    assert sorted(x.name for x in d.iterdir()) == []


def test_download_feat_404(zen, tmp_path, monkeypatch):
    def dl_404(url, filename):
        raise _http_404()
    monkeypatch.setattr(af.mio, "dl_file", dl_404)
    with pytest.raises(FileNotFoundError, match=r"apx_feat.hdf is not in the Zenodo record "
                                                r"https://zenodo.org/records/123/ \(HTTP 404"):
        af.download_feat(path=tmp_path / "data" / "s.hdf")
    assert sorted(x.name for x in (tmp_path / "data").iterdir()) == []


def test_load_feat_404_falls_back_to_build(zen, tmp_path, monkeypatch, capsys):
    def dl_404(url, filename):
        raise _http_404()
    monkeypatch.setattr(af.mio, "dl_file", dl_404)
    monkeypatch.setattr(af, "DEFAULT_SDATE", SD)
    p = tmp_path / "data" / "s.hdf"
    tab, rep = af.load_feat("2020-12-01", "2020-12-02", update=False, path=p)
    out = capsys.readouterr().out
    assert "could not download the driver store (FileNotFoundError" in out and "Building" in out
    assert rep["downloaded"] is False and rep["updated"] is True
    assert ("omni2", pd.Timestamp(SD), pd.Timestamp("2021-06-01")) in zen.world.calls


def test_load_feat_downloads_then_updates(zen, tmp_path, monkeypatch):
    p = tmp_path / "data" / "s.hdf"
    tab, rep = af.load_feat("2020-12-01", "2020-12-02", path=p)
    assert rep["downloaded"] is True and rep["updated"] is True
    assert zen.urls and rep["coverage_end"] == "2021-04-01 00:00:00"
    _, _, drv, meta = read(p)
    assert meta["last_counts"]["recompute"]["mode"] == "splice"
    assert tab.index.max() == pd.Timestamp("2020-12-02")
    # update=False with a missing store: downloaded, not updated
    p2 = tmp_path / "data2" / "s.hdf"
    _, rep = af.load_feat("2020-10-01", "2020-10-02", update=False, path=p2)
    assert rep["downloaded"] is True and rep["updated"] is False
    assert read(p2)[3]["coverage_end"] == read(zen.src)[3]["coverage_end"]


def test_download_feat_respects_lock(zen, tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    p = d / "s.hdf"
    lock = af._lock_path(p)
    lock.write_text("other process downloading")

    def other_finishes(s):                  # the other process places the store meanwhile
        shutil.copy(zen.src, p)
    monkeypatch.setattr(af, "_sleep", other_finishes)
    assert af.download_feat(path=p) == p
    assert zen.urls == [] and lock.is_file()
    # never released: TimeoutError after LOCK_WAIT, nothing placed
    p.unlink()
    monkeypatch.setattr(af, "_sleep", lambda s: None)
    monkeypatch.setattr(af, "LOCK_WAIT", pd.Timedelta("-1s"))
    with pytest.raises(TimeoutError, match="held by another process"):
        af.download_feat(path=p)
    assert not p.exists() and zen.urls == [] and lock.is_file()
    lock.unlink()
