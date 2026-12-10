"""den_fx outputs against golden snapshots recorded from the code before the
2026-12 refactor (tests/data/fx_golden/make_fx_golden.py).

Values, columns (and order), shapes and the columns passed to the model must
be unchanged. Only the dtypes of the grid frames changed by decision: native
float64/datetime64[ns] instead of the former accidental object dtype.
"""
import json
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skops")
pytest.importorskip("EUVpy")
pytest.importorskip("cartopy")

import fx_synth as fs  # noqa: E402

pytestmark = pytest.mark.usefixtures("fx_data_dir")


@pytest.fixture(scope="module")
def golden():
    with np.load(fs.GOLDEN_DIR / "fx_golden_standin.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def meta():
    return json.loads((fs.GOLDEN_DIR / "fx_golden_meta.json").read_text())


@pytest.fixture
def fx():
    import importlib
    mod = importlib.import_module("mltdm.den_fx.fx_den")
    return mod


def _event(fx, m):
    from mltdm.den_fx import fx_feat
    ev = fx_feat.load_feat(sdate=fs.WIN_S, edate="2005-08-24 12:10:00")
    return ev[m.feat_cols + ["DateTime"]]


def _assert_native(df, extra_float=()):
    for c in df.columns:
        if c == "DateTime":
            assert str(df[c].dtype) == "datetime64[ns]", (c, df[c].dtype)
        else:
            assert str(df[c].dtype) == "float64", (c, df[c].dtype)


@pytest.mark.parametrize("key,north", [("grid_N", True), ("grid_S", False)])
def test_make_grid(fx, golden, key, north):
    m = fs.make_standin(fx.fx_den)
    g = m.make_grid(_event(fx, m), north=north)
    fs.assert_frame_matches_golden(g, golden, key)
    _assert_native(g)


def test_make_grid_series(fx, golden):
    m = fs.make_standin(fx.fx_den)
    g = m.make_grid(_event(fx, m).iloc[1], north=True)
    fs.assert_frame_matches_golden(g, golden, "grid_series")
    _assert_native(g)


def test_make_geo_grid(fx, golden):
    m = fs.make_standin(fx.fx_den)
    g = m.make_geo_grid(_event(fx, m))
    fs.assert_frame_matches_golden(g, golden, "geo_grid")
    _assert_native(g)


@pytest.mark.parametrize("key,hemi,dropAE", [("mlt_N", "North", True), ("mlt_S", "South", True),
                                             ("mlt_N_AE", "North", False)])
def test_pred_den_mlt(fx, golden, meta, key, hemi, dropAE):
    m = fs.make_standin(fx.fx_den, dropAE=dropAE)
    with pytest.warns(UserWarning, match="1 of 7 feature rows"):
        g = m.pred_den_mlt(sdate=fs.WIN_S, edate=fs.WIN_E, hemisphere=hemi)
    fs.assert_frame_matches_golden(g, golden, key)
    fs.assert_frame_matches_golden(m.den, golden, key + "_den")
    assert m.rfmod.last_columns == meta["predict_columns"][key]
    assert m.north is (hemi == "North")
    _assert_native(g)


def test_pred_den_geo(fx, golden, meta):
    m = fs.make_standin(fx.fx_den)
    with pytest.warns(UserWarning):
        g = m.pred_den_geo(sdate=fs.WIN_S, edate=fs.WIN_E)
    fs.assert_frame_matches_golden(g, golden, "geo")
    assert m.rfmod.last_columns == meta["predict_columns"]["geo"]
    _assert_native(g)


def _check_orb_changed_rows(o, m):
    """Rows that matched no feature row before: now the nearest row (12:00)."""
    from mltdm.den_fx import fx_feat
    ref = fx_feat.load_feat(sdate=fs.WIN_S)
    for i in fs.ORB_CHANGED_ROWS:
        for c in m.feat_cols:
            assert o[c].iloc[i] == ref[c].iloc[0], c
        assert np.isfinite(o["400 km den"].iloc[i])


def test_pred_den_orb(fx, golden, meta):
    m = fs.make_standin(fx.fx_den)
    spos = fs.orbit_positions()
    with pytest.warns(UserWarning):     # positions near the NaN SYM-H row
        o = m.pred_den_orb(spos)
    keep = [i for i in range(len(o)) if i not in fs.ORB_CHANGED_ROWS]
    fs.assert_frame_matches_golden(o.iloc[keep], fs.golden_rows(golden, "orb", keep), "orb")
    _check_orb_changed_rows(o, m)
    # side effect on the caller's frame kept
    fs.assert_frame_matches_golden(spos, golden, "orb_spos_after")
    assert m.rfmod.last_columns == meta["predict_columns"]["orb"]


def test_pred_den_orb_unsorted_and_us(fx, golden):
    """Unsorted input with a custom index and datetime64[us]: same rows as the
    sorted golden, returned in the caller's order with the caller's index."""
    m = fs.make_standin(fx.fx_den)
    spos = fs.orbit_positions()
    perm = np.random.default_rng(3).permutation(len(spos))
    sp = spos.iloc[perm].copy()
    sp.index = [f"p{i}" for i in perm]
    sp["DateTime"] = sp["DateTime"].astype("datetime64[us]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        o = m.pred_den_orb(sp)
    assert list(o.index) == list(sp.index)
    assert o["DateTime"].dtype == sp["DateTime"].dtype
    np.testing.assert_array_equal(o["DateTime"].to_numpy(), sp["DateTime"].to_numpy())
    cols = [str(c) for c in golden["orb__columns"]]
    j = cols.index("400 km den")
    exp = golden[f"orb__c{j}"].copy()
    ref = fs.make_standin(fx.fx_den)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        exp[fs.ORB_CHANGED_ROWS] = ref.pred_den_orb(fs.orbit_positions())["400 km den"].to_numpy()[fs.ORB_CHANGED_ROWS]
    fs.assert_close(o["400 km den"].to_numpy(), exp[perm])
    assert "cos_SatMagLT" in sp.columns and "sin_SatMagLT" in sp.columns


# --- real model ---------------------------------------------------------------

@pytest.fixture(scope="session")
def real_noAE():
    """The real noAE model, loaded once per session (session fixtures are set
    up before fx_data_dir redirects data_dir, so this is the real data_dir)."""
    import mltdm
    from pathlib import Path
    from skops.io import load as sio_load
    return sio_load(Path(mltdm.c_dat["data_dir"]) / mltdm.c_dat["fxnoAE_m"], trusted=["sklearn.tree._tree.Tree"])


@pytest.fixture(scope="session")
def real_golden():
    path = fs.GOLDEN_DIR / "fx_golden_real_noAE.npz"
    if not path.is_file():
        pytest.skip(f"{path} not found")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


@pytest.mark.slow
@pytest.mark.needs_fx_model
def test_real_model_golden(fx, real_golden, real_noAE, fx_data_dir):
    rf = real_noAE
    X = fs.real_model_X()
    assert list(X.columns) == [str(c) for c in real_golden["rows_columns"]]
    # n_jobs > 1: the trees are summed in a varying order (last-bit differences)
    np.testing.assert_allclose(rf.predict(X) * (10**-12), real_golden["rows_den"], rtol=1e-12, atol=0)

    m = fs.make_standin(fx.fx_den)
    m.rfmod = rf
    g = m.pred_den_mlt(sdate=fs.WIN_S, hemisphere="North")      # edate=None now works
    fs.assert_frame_matches_golden(g, real_golden, "mlt_N", rtol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        o = m.pred_den_orb(fs.orbit_positions())
    keep = [i for i in range(len(o)) if i not in fs.ORB_CHANGED_ROWS]
    fs.assert_frame_matches_golden(o.iloc[keep], fs.golden_rows(real_golden, "orb", keep), "orb", rtol=1e-12)
    _check_orb_changed_rows(o, m)
