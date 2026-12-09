"""Network tests of the den_apx driver readers (8.11, 8.12).

Skipped unless run with ``-m network`` or MLTDM_RUN_NETWORK=1. If the OMNI2 server
(SPDF) is unreachable, set MLTDM_OMNI2_DIR to a folder of omni2_YYYY.dat files to
use local files for the OMNI2 side of the F10.7 comparison (8.12).
"""
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mltdm
from mltdm import io as mio

pytestmark = pytest.mark.network

OMNI2_DIR = os.environ.get("MLTDM_OMNI2_DIR") or None


def _listing(*dirs):
    out = set()
    for d in dirs:
        d = Path(d)
        if d.is_dir():
            out |= {(str(d), p.name, p.stat().st_size) for p in d.iterdir()}
    return out


def _watched_dirs():
    return [Path(mltdm.c_dat["data_dir"]), Path.cwd(), Path(tempfile.gettempdir())]


def _latest_full_omni2_year():
    """Latest year before the current one; OMNI2 is usually complete within weeks."""
    return pd.Timestamp.now().year - 1


def test_omni2_stream_writes_nothing():
    """8.11: stream one OMNI2 year into memory; nothing new appears on disk."""
    year = _latest_full_omni2_year() - 1
    before = _listing(*_watched_dirs())
    df = mio.omni2_hourly(f"{year}-01-01", f"{year}-12-31 23:00")  # always streams
    after = _listing(*_watched_dirs())
    new = {(d, n) for d, n, _ in after} - {(d, n) for d, n, _ in before}
    assert not any(n.startswith("omni2") for _, n in new), new
    assert not any(d == mltdm.c_dat["data_dir"] for d, _ in new), new
    assert len(df) in (8760, 8784)
    assert df["Dst"].notna().mean() > 0.99 and df["F107"].notna().mean() > 0.95


def test_kyoto_month():
    """8.11: the current month of real-time Dst."""
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    s = now.to_period("M").start_time
    df = mio.kyoto_dst_rt(s, now)
    assert list(df.columns) == ["DateTime", "Dst"]
    assert df["DateTime"].min() == s
    assert df["Dst"].notna().sum() > 0
    assert df["Dst"].dropna().abs().max() < 2000


def test_f107_recent_last_60_days():
    """8.11: observed F10.7 for the last 60 days, no file written."""
    before = _listing(*_watched_dirs())
    end = pd.Timestamp.now().normalize()
    df = mio.f107_recent(end - pd.Timedelta(days=60), end)
    after = _listing(*_watched_dirs())
    new = {(d, n) for d, n, _ in after} - {(d, n) for d, n, _ in before}
    assert not any(n.lower().startswith("sw-") for _, n in new), new
    assert not any(d == mltdm.c_dat["data_dir"] for d, _ in new), new
    assert (df["type"] == "OBS").all()
    assert len(df) >= 50
    assert df["Date"].max() >= end - pd.Timedelta(days=5)
    assert df["F107"].between(50, 500).all()


@pytest.mark.slow
def test_f107_consistency_latest_year():
    """8.12: the recent F10.7 source equals OMNI2 F10.7 on the latest full year (§6)."""
    year = _latest_full_omni2_year()
    om = mio.omni2_hourly(f"{year}-01-01", f"{year}-12-31 23:00", cols=("F107",),
                          local_dir=OMNI2_DIR)
    f = om.set_index("DateTime")["F107"].dropna()
    ref = f.groupby(f.index.normalize()).first()          # as REF daily_from_hourly
    if len(ref) < 300:
        pytest.skip(f"OMNI2 {year} not complete yet ({len(ref)} days)")
    cand = mio.f107_recent(f"{year}-01-01", f"{year}-12-31").set_index("Date")["F107"]
    j = pd.concat([ref.rename("o"), cand.rename("c")], axis=1, join="inner").dropna()
    d = j["c"] - j["o"]
    assert len(d) > 300
    assert d.abs().median() <= 0.5
    # no annual cycle: monthly mean differences within +-0.5 sfu
    assert d.groupby(d.index.month).mean().abs().max() <= 0.5
    # the observed (not 1 AU adjusted) flux would fail: check the test can detect it
    obs = mio.f107_recent(f"{year}-01-01", f"{year}-12-31",
                          col="F10.7_OBS").set_index("Date")["F107"]
    d_obs = (obs - ref).dropna()
    assert d_obs.groupby(d_obs.index.month).mean().abs().max() > 1.0


@pytest.mark.slow
def test_setup_downloads_and_verifies(tmp_path, monkeypatch):
    """den_apx.setup() from the Zenodo record into a temporary data_dir (horizon 48 only).

    Downloads the whole archive (~840 MB). Skipped while the record has no
    apx_model.tar.gz (a new Zenodo version must be uploaded first).
    """
    import importlib
    import json
    from urllib.parse import urljoin

    import requests

    from mltdm.den_apx import apx_feat as af
    su = importlib.import_module("mltdm.den_apx.setup")

    name = mltdm.c_dat.get("apx_model", "apx_model.tar.gz")
    try:
        record = su._record_url()       # resolves the DOI if mltdm was imported offline
    except RuntimeError as err:
        pytest.skip(str(err))
    url = urljoin(urljoin(record, "files/"), name)
    try:
        r = requests.head(url, allow_redirects=True, timeout=30)
    except requests.exceptions.RequestException as err:
        pytest.skip(f"Zenodo unreachable ({type(err).__name__})")
    if r.status_code == 404:
        pytest.skip(f"{name} is not (yet) in the Zenodo record {record} (HTTP 404)")
    r.raise_for_status()

    data = tmp_path / "data"
    monkeypatch.setitem(mltdm.c_dat, "data_dir", str(data))
    calls = []
    monkeypatch.setattr(af, "update_feat", lambda **kw: calls.append(kw) or {})
    su.setup(horizons=[48])
    mdir = data / mltdm.c_dat.get("apx_model_dir", "apx_model")
    assert sorted(p.name for p in mdir.iterdir()) == ["VERSION.json", "h48"]
    assert json.loads((mdir / "VERSION.json").read_text())["model"] == "OH_sur"
    # the store is a separate Zenodo file (downloaded by setup; built on first use if absent)
    feat = data / mltdm.c_dat.get("apx_feat", "apx_feat.hdf")
    assert len(calls) == (1 if feat.is_file() else 0)
    assert not (data / name).exists()


def test_download_feat_from_zenodo(tmp_path, monkeypatch):
    """den_apx.download_feat() from the Zenodo record into a temporary folder.

    Skipped while the record has no apx_feat.hdf (HTTP 404: a new Zenodo
    version with the store as a separate file must be uploaded first).
    """
    import requests

    from mltdm.den_apx import apx_feat as af

    p = tmp_path / "apx_feat.hdf"
    try:
        af.download_feat(path=p)
    except FileNotFoundError as err:
        pytest.skip(f"store not (yet) on Zenodo: {err}")
    except RuntimeError as err:
        if "resolve the Zenodo record" in str(err) or "Resolving the Zenodo record" in str(err):
            pytest.skip(str(err))
        raise
    except requests.exceptions.RequestException as err:
        pytest.skip(f"Zenodo unreachable ({type(err).__name__})")
    meta = af.read_meta(p)
    assert pd.Timestamp(meta["coverage_start"]) <= pd.Timestamp("1995-01-02")
    assert pd.Timestamp(meta["coverage_end"]) >= pd.Timestamp("2026-11-01")
    assert sorted(x.name for x in tmp_path.iterdir()) == ["apx_feat.hdf"]
    _, _, drv, _ = af._read_store(p)
    assert list(drv.columns[:len(af.DRIVER_COLUMNS)]) == list(af.DRIVER_COLUMNS)
