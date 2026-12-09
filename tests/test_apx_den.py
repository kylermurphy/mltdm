"""den_apx user API (plan 8.4 lead-time mapping, 8.8 API, 8.3 at API level).

Model-dependent tests (``needs_model``) use the real driver store
(``data_dir/apx_feat.hdf``) read-only with ``update=False``; no network.
"""
import importlib
import warnings

import numpy as np
import pandas as pd
import pytest

import mltdm
from mltdm.subsol import subsol
from mltdm.den_apx import apx_feat as af
from mltdm.den_apx import apx_model as am

# the module (mltdm.den_apx.apx_den is the class, as den_fx.fx_den)
ad = importlib.import_module("mltdm.den_apx.apx_den")

H = pd.Timedelta(hours=1)
REF_WINDOW = (pd.Timestamp("2014-01-01"), pd.Timestamp("2015-10-15"))   # store != REF drivers here
T0 = pd.Timestamp("2010-06-01 06:00")                                   # a quiet historical time


# ─────────────────────────────────────────────────────────────────────────────
# 8.4 lead-time mapping (no model needed)
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("lead,tau", [(0, 0), (0.5, 1), (4, 6), (6, 6), (30, 36), (48, 48),
                                      (1, 1), (2.0001, 3), (47.5, 48)])
def test_horizon_for(lead, tau):
    assert ad.horizon_for(lead) == tau
    assert ad.apx_den(update=False).horizon_for(lead) == tau


@pytest.mark.parametrize("lead", [49, -1, 48.01, -1e-6, np.nan])
def test_horizon_for_errors(lead):
    with pytest.raises(ValueError):
        ad.horizon_for(lead)


def test_horizons_vectorised_matches_scalar():
    leads = np.array([0, 0.25, 1, 1.5, 3, 3.01, 9, 11, 12, 13, 18, 23, 24, 25, 36, 40, 48])
    ns = np.round(leads * 3.6e12).astype(np.int64)
    assert ad._horizons_for_ns(ns).tolist() == [ad.horizon_for(x) for x in leads]
    with pytest.raises(ValueError, match="lead"):
        ad._horizons_for_ns(np.array([49 * 3600 * 10**9]))


def test_grid_setup_no_model():
    m = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, update=False)
    assert m.geoLat_msh.shape == (6, 4) and m.satlt_mesh_N.shape == (3, 4)
    np.testing.assert_allclose(m.geoLat, np.linspace(-89, 89, 6))
    np.testing.assert_allclose(m.geoLon, np.linspace(-179, 179, 4))
    np.testing.assert_allclose(m.lt, [0, 6, 12, 18])
    np.testing.assert_allclose(m.satLat_N1, np.degrees(np.arccos(np.linspace(0.999, 0.001, 3))))
    np.testing.assert_allclose(m.alts, np.arange(100, 701, 10.0))
    assert m.models == {}                       # lazy
    with pytest.raises(ValueError):
        ad.apx_den(alt=750, update=False)


def test_time_conversion():
    t = ad._to_naive_utc("2020-01-01 12:00")
    assert t.dtype == "datetime64[ns]" and t[0] == pd.Timestamp("2020-01-01 12:00")
    assert ad._to_naive_utc(np.datetime64("2020-01-01T12:00"))[0] == t[0]
    assert ad._to_naive_utc(pd.Timestamp("2020-01-01 12:00"))[0] == t[0]
    with pytest.warns(UserWarning, match="tz-aware"):
        u = ad._to_naive_utc(pd.Timestamp("2020-01-01 14:00", tz="Europe/Berlin"))
    assert u[0] == pd.Timestamp("2020-01-01 13:00")
    with pytest.warns(UserWarning, match="mixed"):
        u = ad._to_naive_utc([pd.Timestamp("2020-01-01 14:00", tz="Europe/Berlin"),
                              pd.Timestamp("2020-01-01 08:00", tz="America/New_York")])
    assert (u == pd.Timestamp("2020-01-01 13:00")).all()


def test_lon_lt_helpers():
    t = pd.DatetimeIndex(["2020-01-01 06:30", "2020-01-01 23:00"])
    lon = ad._lon_from_lt(t, np.array([12.0, 3.0]))
    np.testing.assert_allclose(lon, [82.5, 60.0])
    np.testing.assert_allclose(ad._solar_lt(t, lon), [12.0, 3.0])
    np.testing.assert_allclose(ad._norm_lon([0, 180, 181, 359, 360, -180]), [0, 180, -179, -1, 0, -180])


# ─────────────────────────────────────────────────────────────────────────────
# 8.8 API (model + real store, read-only)
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def store():
    p = af.store_path()
    if not p.is_file():
        pytest.skip(f"driver store {p} not found")
    return af.read_meta(p)


@pytest.fixture(scope="module")
def m(store):
    return ad.apx_den(n_lat=3, n_lon=4, n_lt=4, device="cpu", update=False)


def _engine(t, lat, lon, alt, tau, table):
    X = af.features_for(t, lat, lon, tau, table)
    return am.load_horizon(tau, device="cpu").predict_points(X, alt)


@pytest.mark.needs_model
def test_pred_den_equals_engine_and_golden(m, golden):
    t = pd.to_datetime(golden["times"])
    r = m.pred_den(t, golden["lat"], golden["lon"], golden["alt"])
    assert list(r.columns) == ["DateTime", "lat", "lon", "alt", "den", "ln_den", "horizon_h", "prelim"]
    assert r["DateTime"].dtype == "datetime64[ns]"
    assert r["den"].dtype == np.float64 and r["ln_den"].dtype == np.float64
    np.testing.assert_allclose(r["den"], np.exp(r["ln_den"]), rtol=1e-14)
    assert (r["horizon_h"] == 0).all() and not r["prelim"].any()
    # = the engine on features_for from the same store
    table, _ = af.load_feat(t.min(), t.max(), update=False)
    ln = _engine(t, golden["lat"], golden["lon"], golden["alt"], 0, table)
    np.testing.assert_allclose(r["ln_den"], ln, atol=1e-10, rtol=0)
    # = REF golden values where the store holds REF's (training-era OMNI2) drivers
    out = (t < REF_WINDOW[0]) | (t > REF_WINDOW[1])
    d = np.abs(r["ln_den"].to_numpy() - golden["pts_h00"])
    assert out.sum() >= 400
    assert (d[out] < 1e-5).all(), f"{int((d[out] >= 1e-5).sum())} of {int(out.sum())} differ"


@pytest.mark.needs_model
@pytest.mark.parametrize("h", (6, 48))
def test_pred_den_golden_horizons(m, golden, h):
    t = pd.to_datetime(golden["times"])
    out = (t < REF_WINDOW[0]) | (t > REF_WINDOW[1])
    r = m.pred_den(t[out], golden["lat"][out], golden["lon"][out], golden["alt"][out], horizon=h)
    assert (r["horizon_h"] == h).all()
    np.testing.assert_allclose(r["ln_den"], golden[f"pts_h{h:02d}"][out], atol=1e-5, rtol=0)


@pytest.mark.needs_model
def test_pred_den_broadcast_and_orb(m):
    r = m.pred_den(T0, [-30.0, 0.0, 30.0], 10.0, 400.0)
    assert len(r) == 3 and (r["DateTime"] == T0).all() and (r["alt"] == 400).all()
    ts = pd.date_range(T0, periods=4, freq="20min")
    spos = pd.DataFrame({"DateTime": ts, "lat": [0, 10, 20, 30.0], "lon": [350.0, 0, 10, 20],
                         "alt": [300, 350, 400, 450.0], "obs": 1.0}, index=[5, 6, 7, 8])
    before = spos.copy()
    o = m.pred_den_orb(spos)
    pd.testing.assert_frame_equal(spos, before)               # not mutated
    assert list(o.columns) == list(spos.columns) + ["den", "ln_den", "horizon_h", "prelim"]
    assert o.index.equals(spos.index)
    p = m.pred_den(ts, spos["lat"].to_numpy(), spos["lon"].to_numpy(), spos["alt"].to_numpy())
    np.testing.assert_array_equal(o["den"].to_numpy(), p["den"].to_numpy())
    with pytest.raises(KeyError):
        m.pred_den_orb(spos.drop(columns="alt"))
    with pytest.raises(ValueError, match="lengths"):
        m.pred_den(ts, [0, 1.0], 0, 400)


@pytest.mark.needs_model
def test_geo_grid(m):
    r = m.pred_den_geo(T0, T0 + 2 * H, alt=250)
    assert list(r.columns) == ["DateTime", "lat", "lon", "alt", "den", "ln_den", "sbslon",
                               "horizon_h", "prelim", "250 km den"]
    assert len(r) == 3 * 6 * 4
    np.testing.assert_array_equal(r["250 km den"], r["den"])
    one = r[r["DateTime"] == T0 + H]
    np.testing.assert_allclose(one["lat"].to_numpy().reshape(6, 4), m.geoLat_msh)
    np.testing.assert_allclose(one["lon"].to_numpy().reshape(6, 4), m.geoLon_msh)
    _, sbs = subsol(np.array([np.datetime64(T0 + H, "ns")]))
    np.testing.assert_allclose(one["sbslon"], sbs[0])
    # values = point predictions
    p = m.pred_den(one["DateTime"], one["lat"].to_numpy(), one["lon"].to_numpy(), 250.0)
    np.testing.assert_allclose(one["ln_den"].to_numpy(), p["ln_den"].to_numpy(), atol=1e-12)
    d = m.pred_den_geo(T0)
    assert len(d) == 24 and "400 km den" in d and (d["alt"] == 400).all()


@pytest.mark.needs_model
def test_lt_grid(m):
    t = T0 + pd.Timedelta("1h30min")
    r = m.pred_den_lt(t, hemisphere="South")
    assert m.north is False
    assert list(r.columns) == ["DateTime", "lat", "lt", "lon", "alt", "den", "ln_den",
                               "horizon_h", "prelim", "400 km den"]
    assert len(r) == 3 * 4
    np.testing.assert_allclose(r["lt"].to_numpy().reshape(3, 4), m.LT_mesh)
    np.testing.assert_allclose(r["lat"].to_numpy().reshape(3, 4), m.satlt_mesh_S)
    ut = 7.5
    np.testing.assert_allclose(r["lon"], (15 * (r["lt"] - ut) + 180) % 360 - 180)
    np.testing.assert_allclose((ut + r["lon"] / 15) % 24, r["lt"], atol=1e-12)
    assert (r["lon"] >= -180).all() and (r["lon"] < 180).all()
    n = m.pred_den_lt(t, edate=t + H, hemisphere="North")
    assert m.north is True and len(n) == 24 and (n["lat"] > 0).all()
    with pytest.raises(ValueError):
        m.pred_den_lt(t, hemisphere="East")


@pytest.mark.needs_model
def test_profile(m):
    p = m.pred_den_profile(T0, [-60.0, 45.0], [10.0, 200.0], parts=True)
    nalt = len(m.alts)
    assert len(p) == 2 * nalt
    assert list(p.columns) == ["DateTime", "lat", "lon", "alt", "den", "ln_den", "H_eff",
                               "horizon_h", "prelim", "surrogate", "f_O", "delta_O", "delta_H", "g"]
    for k in range(2):
        q = p.iloc[k * nalt:(k + 1) * nalt]
        np.testing.assert_allclose(q["alt"], m.alts)
        assert (np.diff(q["den"].to_numpy()) < 0).all()
        assert (q["H_eff"] > 0).all()
        np.testing.assert_allclose(q["H_eff"], -1 / np.gradient(q["ln_den"].to_numpy(), m.alts))
    assert (p["lon"].iloc[nalt:] == -160).all()               # 200 deg normalised
    rec = p["surrogate"] + p["delta_O"] * p["f_O"] + p["delta_H"] * p["g"]
    np.testing.assert_allclose(rec, p["ln_den"], atol=1e-6)
    assert ((p["f_O"] >= 0) & (p["f_O"] <= 1)).all()
    # profile route = point route
    q = m.pred_den(p["DateTime"], p["lat"].to_numpy(), p["lon"].to_numpy(), p["alt"].to_numpy())
    np.testing.assert_allclose(p["ln_den"].to_numpy(), q["ln_den"].to_numpy(), atol=1e-6)
    with pytest.raises(ValueError):
        m.pred_den_profile(T0, 0, 0, alts=[90, 200])


@pytest.mark.needs_model
def test_altlat(m):
    lats = np.array([-60.0, 0.0, 60.0])
    alts = np.array([200.0, 400.0, 600.0])
    t = T0 + pd.Timedelta("30min")                             # UT 6.5 h
    a = m.pred_den_altlat(t, lt=14.0, lats=lats, alts=alts)
    assert list(a.columns) == ["DateTime", "lat", "lon", "lt", "alt", "den", "ln_den",
                               "horizon_h", "prelim"]
    assert len(a) == 9
    np.testing.assert_allclose(a["lat"].to_numpy().reshape(3, 3), np.repeat(lats, 3).reshape(3, 3))
    np.testing.assert_allclose(a["alt"].to_numpy().reshape(3, 3)[0], alts)
    np.testing.assert_allclose(a["lon"], 15 * (14.0 - 6.5))
    assert (a["lt"] == 14.0).all()
    b = m.pred_den_altlat(t, lon=a["lon"].iloc[0], lats=lats, alts=alts)
    np.testing.assert_allclose(b["lt"], 14.0)
    np.testing.assert_allclose(a["ln_den"], b["ln_den"], atol=1e-12)
    d = m.pred_den_altlat(t, lon=-170.0)
    assert len(d) == len(m.geoLat) * len(m.alts)
    with pytest.raises(ValueError, match="exactly one"):
        m.pred_den_altlat(t, lon=0, lt=12)
    with pytest.raises(ValueError, match="exactly one"):
        m.pred_den_altlat(t)


# ── validation ────────────────────────────────────────────────────────────────
@pytest.mark.needs_model
def test_validation(m):
    for alt in (99.0, 701.0):
        with pytest.raises(ValueError, match="100..700"):
            m.pred_den(T0, 0, 0, alt)
    with pytest.raises(ValueError, match="100..700"):
        m.pred_den_geo(T0, alt=50)
    with pytest.raises(ValueError, match="latitude"):
        m.pred_den(T0, 91.0, 0, 400)
    with pytest.raises(ValueError, match="longitude"):
        m.pred_den(T0, 0, 361.0, 400)
    with pytest.raises(ValueError, match="horizon_for"):
        m.pred_den(T0, 0, 0, 400, horizon=5)
    a = m.pred_den(T0, [10, 20, 30.0], [-170.0, -10.0, 100.0], 400)
    b = m.pred_den(T0, [10, 20, 30.0], [190.0, 350.0, 100.0], 400)
    np.testing.assert_array_equal(a["den"], b["den"])
    np.testing.assert_array_equal(a["lon"], b["lon"])          # output lon normalised
    with pytest.warns(UserWarning, match="tz-aware"):
        c = m.pred_den(pd.Timestamp(T0).tz_localize("UTC").tz_convert("US/Eastern"),
                       [10, 20, 30.0], [-170.0, -10.0, 100.0], 400)
    pd.testing.assert_frame_equal(a, c)
    s = m.pred_den(str(T0), [10, 20, 30.0], [-170.0, -10.0, 100.0], 400)
    pd.testing.assert_frame_equal(a, s)


# ── prelim ────────────────────────────────────────────────────────────────────
@pytest.mark.needs_model
def test_prelim(m, store):
    if not store.get("prelim_start"):
        pytest.skip("store holds no near-real-time rows")
    tp = pd.Timestamp(store["prelim_start"]) + 2 * H
    assert tp <= pd.Timestamp(store["coverage_end"])
    with pytest.raises(ValueError, match="prelim=True"):
        m.pred_den(tp, 0, 0, 400)
    r = m.pred_den([tp, tp - 72 * H], 0, 0, 400, prelim=True)
    assert r["prelim"].tolist() == [True, False]
    assert np.isfinite(r["den"]).all()
    g = m.pred_den_geo(tp, prelim=True)
    assert g["prelim"].all()
    assert not m.pred_den(tp - 72 * H, 0, 0, 400)["prelim"].any()


# ── strict ────────────────────────────────────────────────────────────────────
@pytest.mark.needs_model
def test_strict_false_nan(m, store):
    end = pd.Timestamp(store["coverage_end"])
    t = [pd.Timestamp("1994-06-01"), T0, end + 5 * H]
    with pytest.raises(ValueError, match="No driver data"):
        m.pred_den(t, 0, 0, 400, prelim=True)
    with pytest.warns(UserWarning, match="No driver data"):
        r = m.pred_den(t, 0, 0, 400, prelim=True, strict=False)
    assert np.isnan(r["den"].iloc[0]) and np.isnan(r["den"].iloc[2])
    assert np.isfinite(r["den"].iloc[1])
    assert not r["prelim"].iloc[[0, 2]].any()
    with pytest.warns(UserWarning):
        p = m.pred_den_profile(t[0], 0, 0, alts=[200, 300], strict=False)
    assert p["den"].isna().all()


# ── forecast mode ─────────────────────────────────────────────────────────────
@pytest.mark.needs_model
def test_forecast_mode(m):
    I = T0
    leads = [0, 0.5, 4, 30, 48]
    t = I + pd.to_timedelta(leads, unit="h")
    r = m.pred_den(t, 20.0, -40.0, 350.0, issue_time=I)
    assert r["horizon_h"].tolist() == [0, 1, 6, 36, 48]
    for k, tau in enumerate(r["horizon_h"]):
        q = m.pred_den(t[k], 20.0, -40.0, 350.0, horizon=int(tau))
        assert q["ln_den"].iloc[0] == r["ln_den"].iloc[k]
    # drivers used have T <= I
    table, _ = af.load_feat(t.min(), I, update=False)
    for k, tau in enumerate(r["horizon_h"]):
        used = af.features_at([t[k]], pd.DataFrame({"_T": table.index}, index=table.index), tau)["_T"]
        assert used.iloc[0] <= I
    with pytest.raises(ValueError, match="lead"):
        m.pred_den(I + 49 * H, 0, 0, 400, issue_time=I)
    with pytest.raises(ValueError, match="lead"):
        m.pred_den(I - H, 0, 0, 400, issue_time=I)
    with pytest.raises(ValueError, match="either"):
        m.pred_den(I, 0, 0, 400, horizon=6, issue_time=I)
    g = m.pred_den_geo(I, I + 6 * H, freq="3h", issue_time=I)
    assert sorted(set(g["horizon_h"])) == [0, 3, 6]


@pytest.mark.needs_model
def test_forecast_causality_assertion_trips(m, monkeypatch):
    """If the lead-time rule and the truncation were both broken, the assert catches it."""
    I = T0
    mm = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, device="cpu", update=False)
    mm.pred_den(I + 12 * H, 0, 0, 400)                         # cache drivers beyond I
    monkeypatch.setattr(ad, "_horizons_for_ns", lambda lead: np.zeros(len(lead), int))
    monkeypatch.setattr(ad, "_causal_table", lambda table, issue: table)
    with pytest.raises(AssertionError, match="causality"):
        mm.pred_den(I + 4 * H, 0, 0, 400, issue_time=I)


@pytest.mark.needs_model
def test_forecast_causality_truncated_store(m, store, tmp_path):
    """8.3 at API level: a store built only from data available at I gives identical forecasts."""
    I = pd.Timestamp("2012-03-08 13:00")
    rd, rf, _, _ = af._read_store(af.store_path())
    rd = rd[rd["DateTime"] + H <= I].reset_index(drop=True)
    rf = rf[rf["Date"] + pd.Timedelta(hours=22) <= I].reset_index(drop=True)
    drv = af.drivers_from_raw(rd, rf)
    p = tmp_path / "trunc.hdf"
    af._write_store(p, rd, rf, drv, af._meta(rd, rf, drv, rd["DateTime"].min(), I))
    mt = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, device="cpu", update=False, feat_path=p)
    t = I + pd.to_timedelta([0, 0.5, 2, 5, 11, 20, 30, 47], unit="h")
    a = m.pred_den(t, 50.0, 120.0, 450.0, issue_time=I)
    b = mt.pred_den(t, 50.0, 120.0, 450.0, issue_time=I)
    pd.testing.assert_frame_equal(a, b)
    ga = m.pred_den_lt(I + 3 * H, issue_time=I)
    gb = mt.pred_den_lt(I + 3 * H, issue_time=I)
    pd.testing.assert_frame_equal(ga, gb)


@pytest.mark.needs_model
def test_driver_cache_reused(store):
    mm = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, device="cpu", update=False)
    calls = []
    orig = af.load_feat

    def spy(*a, **k):
        calls.append(a)
        return orig(*a, **k)

    import unittest.mock as um
    with um.patch.object(af, "load_feat", spy):
        mm.pred_den(T0, 0, 0, 400)
        mm.pred_den(T0 - 6 * H, 0, 0, 400, horizon=6)          # inside the cached span
        assert len(calls) == 1
        mm.pred_den(T0 + 100 * H, 0, 0, 400)
        assert len(calls) == 2


# ── F10.7 age through the API (synthetic store) ───────────────────────────────
@pytest.mark.needs_model
def test_stalled_f107_api(tmp_path):
    hours = pd.date_range("2020-01-01", "2020-03-31 23:00", freq="h")
    days = pd.date_range("2020-01-01", "2020-03-20", freq="D")
    rd = af._clean_raw(pd.DataFrame({"DateTime": hours, "Dst": -10.0 - np.arange(len(hours)) % 7,
                                     "src": "omni2"}), "DateTime", "Dst")
    rf = af._clean_raw(pd.DataFrame({"Date": days, "F107": 100.0 + np.arange(len(days)) % 5,
                                     "src": "omni2"}), "Date", "F107")
    rd.loc[rd["DateTime"] >= "2020-03-15", "src"] = "kyoto_rt"
    rf.loc[rf["Date"] >= "2020-03-15", "src"] = "celestrak"
    drv = af.drivers_from_raw(rd, rf)
    p = tmp_path / "stall.hdf"
    af._write_store(p, rd, rf, drv, af._meta(rd, rf, drv, "2020-01-01", "2020-04-01"))
    mm = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, device="cpu", update=False, feat_path=p)
    ok = pd.Timestamp("2020-03-22 12:00")
    bad = pd.Timestamp("2020-03-28 12:00")
    assert mm.pred_den(ok, 0, 0, 400, prelim=True)["prelim"].all()
    with pytest.raises(ValueError, match="prelim=True"):       # prelim reported first
        mm.pred_den(bad, 0, 0, 400)
    with pytest.raises(ValueError, match="F10.7 is stale"):
        mm.pred_den(bad, 0, 0, 400, prelim=True)
    with pytest.warns(UserWarning, match="F10.7 is stale"):
        r = mm.pred_den(bad, 0, 0, 400, prelim=True, strict=False)
    assert np.isfinite(r["den"]).all()
    # forecast mode with prelim driver rows: stale F10.7 raises as well
    with pytest.raises(ValueError, match="near-real-time"):
        mm.pred_den(bad + 6 * H, 0, 0, 400, issue_time=bad, prelim=True)
    # archive rows (historical hindcast): forecast mode only warns
    rf2 = rf.assign(src="omni2")
    rd2 = rd.assign(src="omni2")
    drv2 = af.drivers_from_raw(rd2, rf2)
    p2 = tmp_path / "stall2.hdf"
    af._write_store(p2, rd2, rf2, drv2, af._meta(rd2, rf2, drv2, "2020-01-01", "2020-04-01"))
    m2 = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, device="cpu", update=False, feat_path=p2)
    with pytest.warns(UserWarning, match="historical"):
        m2.pred_den(bad, 0, 0, 400)
    with pytest.warns(UserWarning, match="historical"):
        r2 = m2.pred_den(bad + 6 * H, 0, 0, 400, issue_time=bad)
    assert np.isfinite(r2["den"]).all() and not r2["prelim"].any()


# ─────────────────────────────────────────────────────────────────────────────
# device default from mltdm.yaml apx_device (no model needed)
# ─────────────────────────────────────────────────────────────────────────────
def test_device_default_from_config(monkeypatch):
    monkeypatch.setitem(mltdm.c_dat, "apx_device", "cpu")
    assert ad.apx_den(n_lat=3, n_lon=4, n_lt=4, update=False).device == "cpu"
    assert ad.apx_den(n_lat=3, n_lon=4, n_lt=4, update=False, device="cuda").device == "cuda"
    monkeypatch.delitem(mltdm.c_dat, "apx_device")
    assert ad.apx_den(n_lat=3, n_lon=4, n_lt=4, update=False).device == "auto"


# ─────────────────────────────────────────────────────────────────────────────
# times: "now"/"today", mixed formats, NaT (no model needed)
# ─────────────────────────────────────────────────────────────────────────────
def test_now_today_are_utc(monkeypatch):
    monkeypatch.setattr(af, "_utcnow", lambda: pd.Timestamp("2021-03-04 05:06:07"))
    assert ad._to_naive_utc("now")[0] == pd.Timestamp("2021-03-04 05:06:07")
    assert ad._to_naive_utc(" Today ")[0] == pd.Timestamp("2021-03-04")
    t = ad._to_naive_utc(["NOW", "2020-01-01 12:00"])
    assert t.tolist() == [pd.Timestamp("2021-03-04 05:06:07"), pd.Timestamp("2020-01-01 12:00")]
    t = ad._to_naive_utc(pd.Series(["today", "2020-01-01"]))
    assert t[0] == pd.Timestamp("2021-03-04")
    assert ad.apx_den._times("today", "now", "1h")[-1] == pd.Timestamp("2021-03-04 05:00")


def test_mixed_format_strings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = ad._to_naive_utc(["2020-01-01 12:00", "2020-01-02T06:30:00"])
        assert t.tolist() == [pd.Timestamp("2020-01-01 12:00"), pd.Timestamp("2020-01-02 06:30")]
        t = ad._to_naive_utc(["2020-01-01 12:00", "2020/01/02 06:30"])
        assert t[1] == pd.Timestamp("2020-01-02 06:30")
    with pytest.raises(ValueError, match="could not convert"):
        ad._to_naive_utc(["2020-01-01", "not a time"])


def test_nat_with_mixed_tz_raises():
    vals = [pd.Timestamp("2020-01-01 14:00", tz="Europe/Berlin"),
            pd.Timestamp("2020-01-01 08:00", tz="America/New_York"), pd.NaT]
    with pytest.warns(UserWarning, match="mixed"):
        with pytest.raises(ValueError, match="NaT"):
            ad._to_naive_utc(vals)
    with pytest.raises(ValueError, match="NaT"):
        ad._to_naive_utc(["2020-01-01", None])


# ─────────────────────────────────────────────────────────────────────────────
# driver cache and failing updates (synthetic store, no model needed)
# ─────────────────────────────────────────────────────────────────────────────
def _synthetic_store(p, end="2020-03-31 23:00", nrt_from=None, edate="2020-04-01"):
    hours = pd.date_range("2020-01-01", end, freq="h")
    days = pd.date_range("2020-01-01", pd.Timestamp(end).normalize(), freq="D")
    rd = af._clean_raw(pd.DataFrame({"DateTime": hours, "Dst": -10.0 - np.arange(len(hours)) % 7,
                                     "src": "omni2"}), "DateTime", "Dst")
    rf = af._clean_raw(pd.DataFrame({"Date": days, "F107": 100.0 + np.arange(len(days)) % 5,
                                     "src": "omni2"}), "Date", "F107")
    if nrt_from is not None:
        rd.loc[rd["DateTime"] >= nrt_from, "src"] = "kyoto_rt"
        rf.loc[rf["Date"] >= nrt_from, "src"] = "celestrak"
    drv = af.drivers_from_raw(rd, rf)
    af._write_store(p, rd, rf, drv, af._meta(rd, rf, drv, "2020-01-01", edate))
    return drv


def _spy_load(monkeypatch):
    calls = []
    orig = af.load_feat

    def spy(*a, **k):
        calls.append(a)
        return orig(*a, **k)

    monkeypatch.setattr(af, "load_feat", spy)
    return calls


def test_driver_cache_bounded(tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    _synthetic_store(p)
    calls = _spy_load(monkeypatch)
    m = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, update=False, feat_path=p)
    t0 = pd.Timestamp("2020-01-05")
    for k in range(200):                          # 50 days of 6-hourly calls
        t = t0 + k * 6 * H
        m._drivers(t - 2 * H, t)
        assert m.feat.index.max() == t
        assert len(m.feat) <= (ad.CACHE_JOIN / H) + 53
    assert m.feat.index.min() >= t0 + 199 * 6 * H - ad.CACHE_JOIN - 53 * H
    n = len(calls)
    m._drivers(t - 30 * H, t - 3 * H)            # inside the cached span: no reload
    assert len(calls) == n


def test_driver_cache_span_clamped_then_store_extended(tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    _synthetic_store(p, end="2020-03-15 23:00")
    calls = _spy_load(monkeypatch)
    m = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, update=False, feat_path=p)
    lo, hi = pd.Timestamp("2020-03-14"), pd.Timestamp("2020-03-20")
    m._drivers(lo, hi)
    assert m._feat_span[1] == pd.Timestamp("2020-03-16 00:00")      # store coverage, not hi
    assert m.feat.index.max() == pd.Timestamp("2020-03-16 00:00")
    m._drivers(lo, pd.Timestamp("2020-03-15 12:00"))                 # covered: cached
    assert len(calls) == 1
    _synthetic_store(p, end="2020-03-31 23:00")                     # another process extends it
    tab = m._drivers(lo, hi)
    assert len(calls) == 2 and tab.index.max() == hi
    assert m._feat_span == (lo - 50 * H, hi)
    m._drivers(lo, hi)
    assert len(calls) == 2


def test_driver_cache_prelim_reloaded_after_interval(tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    _synthetic_store(p, nrt_from="2020-03-15")
    now = {"t": pd.Timestamp("2020-04-01 00:00")}
    monkeypatch.setattr(af, "_utcnow", lambda: now["t"])
    calls = _spy_load(monkeypatch)
    m = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, update=False, feat_path=p)
    lo, hi = pd.Timestamp("2020-03-20"), pd.Timestamp("2020-03-21")
    m._drivers(lo, hi)
    now["t"] += pd.Timedelta("5min")
    m._drivers(lo, hi)
    assert len(calls) == 1
    now["t"] += af.UPDATE_MIN_INTERVAL
    m._drivers(lo, hi)
    assert len(calls) == 2
    # archive-only cache: never reloaded for age
    m._drivers(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-02-02"))
    now["t"] += pd.Timedelta("1D")
    m._drivers(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-02-02"))
    assert len(calls) == 3


def test_drivers_update_failure_uses_store(tmp_path, monkeypatch):
    p = tmp_path / "s.hdf"
    _synthetic_store(p)
    monkeypatch.setattr(af, "_last_failed_update", {})

    def boom(*a, **k):
        raise OSError("SPDF down (simulated)")

    monkeypatch.setattr(af, "update_feat", boom)
    m = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, update=True, feat_path=p)
    with pytest.warns(UserWarning, match="simulated"):
        tab = m._drivers(pd.Timestamp("2020-03-30"), pd.Timestamp("2020-04-05"))
    assert tab.index.max() == pd.Timestamp("2020-04-01 00:00")
    assert "simulated" in m.feat_report["update_error"]


# ─────────────────────────────────────────────────────────────────────────────
# review batch C: validation, parts, plot helpers
# ─────────────────────────────────────────────────────────────────────────────
def test_norm_freq():
    assert ad._norm_freq("1H") == "1h" and ad._norm_freq("H") == "h"
    assert ad._norm_freq("15T") == "15min" and ad._norm_freq("30S") == "30s"
    for f in ("1h", "10min", "1D", "1MS", "2BH", pd.Timedelta("1h")):
        assert ad._norm_freq(f) == f
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = ad.apx_den._times("2020-01-01", "2020-01-01 03:00", "1H")
    assert a.equals(ad.apx_den._times("2020-01-01", "2020-01-01 03:00", "1h"))


def test_times_validation():
    with pytest.raises(ValueError, match="before sdate"):
        ad.apx_den._times("2020-01-02", "2020-01-01", "1h")
    with pytest.raises(ValueError, match="single times"):
        ad.apx_den._times(["2020-01-01", "2020-01-01 05:00"], "2020-01-02", "1h")
    with pytest.raises(ValueError, match="single times"):
        ad.apx_den._times("2020-01-01", ["2020-01-02", "2020-01-03"], "1h")
    t = ad.apx_den._times(["2020-01-01", "2020-01-01 05:00"], None, "1h")   # list of times
    assert len(t) == 2
    assert len(ad.apx_den._times(["2020-01-01"], "2020-01-01 02:00", "1h")) == 3


def test_scalar_alt():
    assert ad._scalar_alt(400) == 400.0 and ad._scalar_alt(np.float32(300)) == 300.0
    # one-element list/array accepted (worked on older numpy; keep it working)
    assert ad._scalar_alt([400]) == 400.0 and ad._scalar_alt(np.array([400.0])) == 400.0
    for a in ([300, 400], np.array([300.0, 400.0])):
        with pytest.raises(ValueError, match="single altitude"):
            ad._scalar_alt(a)


def test_plot_helpers_no_model():
    from mltdm.den_apx import _plot
    t = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=5, freq="10min"))
    lo, hi = _plot.span_edges(t, 2, 2)
    assert lo == t[2] - pd.Timedelta("5min") and hi == t[2] + pd.Timedelta("5min")
    lo, hi = _plot.span_edges(t, 0, 4)
    assert lo == t[0] - pd.Timedelta("5min") and hi == t[4] + pd.Timedelta("5min")
    lo, hi = _plot.span_edges(t[:1], 0, 0)
    assert hi > lo
    rows = pd.DataFrame({"lat": np.repeat([0.0, 0.0, 10.0], 2), "alt": np.tile([100.0, 200.0], 3)})
    lats, alts = _plot.slice_shape(rows)
    assert lats.tolist() == [0.0, 0.0, 10.0] and alts.tolist() == [100.0, 200.0]
    with pytest.raises(ValueError):
        _plot.slice_shape(rows.sort_values("alt", kind="stable"))
    with pytest.raises(ValueError):
        _plot.slice_shape(rows.iloc[:5])


@pytest.mark.needs_model
def test_validation_batch_c(m):
    for lt in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="lt must be finite"):
            m.pred_den_altlat(T0, lt=lt)
    for lon in (np.nan, np.inf):
        with pytest.raises(ValueError, match="longitude"):
            m.pred_den_altlat(T0, lon=lon)
    with pytest.raises(ValueError, match="lats must be one-dimensional"):
        m.pred_den_altlat(T0, lt=12.0, lats=[[0.0, 10.0], [20.0, 30.0]])
    for f in (m.pred_den_geo, m.pred_den_lt):
        with pytest.raises(ValueError, match="single altitude"):
            f(T0, alt=[300, 400])
        with pytest.raises(ValueError, match="before sdate"):
            f(T0, T0 - H)
        with pytest.raises(ValueError, match="single times"):
            f([T0, T0 + H], T0 + 2 * H)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        a = m.pred_den_geo(T0, T0 + 2 * H, freq="1H")
    pd.testing.assert_frame_equal(a, m.pred_den_geo(T0, T0 + 2 * H, freq="1h"))


@pytest.mark.needs_model
def test_profile_parts_ln_equals_plain(m):
    lat, lon = [-60.0, 0.0, 45.0], [10.0, 100.0, -120.0]
    a = m.pred_den_profile(T0, lat, lon)
    b = m.pred_den_profile(T0, lat, lon, parts=True)
    np.testing.assert_allclose(b["ln_den"].to_numpy(), a["ln_den"].to_numpy(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(b["den"].to_numpy(), a["den"].to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(b["H_eff"].to_numpy(), a["H_eff"].to_numpy(), rtol=1e-8)
    pd.testing.assert_frame_equal(b[a.columns.drop(["den", "ln_den", "H_eff"])],
                                  a[a.columns.drop(["den", "ln_den", "H_eff"])])
