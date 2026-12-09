"""den_fx downloads and readers in mltdm.io (dl_file, fism_flare_day, omni,
atomic HDF write, md5 helpers) and den_fx.setup, offline with stand-ins."""
import hashlib
import os
import urllib.error

import numpy as np
import pandas as pd
import pytest
import requests

from mltdm import io

pytestmark = pytest.mark.usefixtures("block_network")


class FakeResp:
    def __init__(self, chunks=(b"",), status=200, headers=None, fail_at=None, text=None):
        self.chunks = list(chunks)
        self.status_code = status
        self.headers = headers or {}
        self.fail_at = fail_at
        self.text = text
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.exceptions.HTTPError(f"{self.status_code} error")
            err.response = self
            raise err

    def iter_content(self, n):
        for i, c in enumerate(self.chunks):
            if self.fail_at == i:
                raise requests.exceptions.ConnectionError("connection reset")
            yield c

    def close(self):
        self.closed = True


@pytest.fixture
def fake_get(monkeypatch):
    state = {"resp": None, "kw": None}

    def get(url, **kw):
        state["kw"] = kw
        state["url"] = url
        return state["resp"]

    def head(url, **kw):
        return FakeResp(headers={})
    monkeypatch.setattr(io.requests, "get", get)
    monkeypatch.setattr(io.requests, "head", head)
    return state


# --- dl_file / dl_file2 ---------------------------------------------------------

@pytest.mark.parametrize("fn", ["dl_file", "dl_file2"])
def test_dl_complete(tmp_path, fake_get, fn):
    data = [b"abc" * 1000, b"def" * 10]
    fake_get["resp"] = FakeResp(data, headers={"Content-Length": str(sum(map(len, data)))})
    out = tmp_path / "sub" / "f.bin"
    getattr(io, fn)("http://x/f.bin", str(out))
    assert out.read_bytes() == b"".join(data)
    assert sorted(p.name for p in out.parent.iterdir()) == ["f.bin"]
    assert fake_get["kw"]["timeout"] == io.DL_TIMEOUT
    assert fake_get["resp"].closed


@pytest.mark.parametrize("fn", ["dl_file", "dl_file2"])
def test_dl_short_keeps_old_file(tmp_path, fake_get, fn):
    out = tmp_path / "f.bin"
    out.write_bytes(b"old")
    fake_get["resp"] = FakeResp([b"x" * 50], headers={"Content-Length": "100"})
    with pytest.raises(IOError, match="Incomplete download"):
        getattr(io, fn)("http://x/f.bin", str(out))
    assert out.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.bin"]


def test_dl_interrupted(tmp_path, fake_get):
    out = tmp_path / "f.bin"
    fake_get["resp"] = FakeResp([b"a", b"b", b"c"], fail_at=1)
    with pytest.raises(requests.exceptions.ConnectionError):
        io.dl_file("http://x/f.bin", str(out))
    assert list(tmp_path.iterdir()) == []


def test_dl_http_error(tmp_path, fake_get):
    fake_get["resp"] = FakeResp(status=404)
    with pytest.raises(requests.exceptions.HTTPError):
        io.dl_file("http://x/f.bin", str(tmp_path / "f.bin"))
    assert list(tmp_path.iterdir()) == []


def test_dl_encoded_no_size_check(tmp_path, fake_get):
    # Content-Length of a compressed body is not the size of the data written
    fake_get["resp"] = FakeResp([b"y" * 500], headers={"Content-Length": "100", "Content-Encoding": "gzip"})
    io.dl_file("http://x/f.bin", str(tmp_path / "f.bin"))
    assert (tmp_path / "f.bin").read_bytes() == b"y" * 500


# --- atomic HDF write / md5 -------------------------------------------------------

def test_write_hdf_atomic(tmp_path):
    df = pd.DataFrame({"DateTime": pd.date_range("2005", periods=3, freq="5min"), "a": [1., 2., 3.]})
    p = tmp_path / "x.hdf"
    io.write_hdf_atomic(df, p, key="k", format="table", data_columns=["DateTime"])
    pd.testing.assert_frame_equal(pd.read_hdf(p, "k"), df)
    io.write_hdf_atomic(df.iloc[:1], p, key="k", format="table")
    assert len(pd.read_hdf(p, "k")) == 1
    assert sorted(x.name for x in tmp_path.iterdir()) == ["x.hdf"]


def test_replace_file_retries(tmp_path, monkeypatch):
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_text("1")
    n = {"i": 0}
    real = os.replace

    def flaky(a, b):
        n["i"] += 1
        if n["i"] < 3:
            raise PermissionError("busy")
        real(a, b)
    monkeypatch.setattr(io.os, "replace", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    io.replace_file(src, dst)
    assert dst.read_text() == "1" and n["i"] == 3
    src.write_text("2")
    n["i"] = -100
    with pytest.raises(PermissionError, match="another process"):
        io.replace_file(src, dst, tries=2)


def test_md5_helpers(tmp_path, monkeypatch):
    p = tmp_path / "m.bin"
    p.write_bytes(b"hello" * 1000)
    assert io.file_md5(p, chunk=7) == hashlib.md5(b"hello" * 1000).hexdigest()

    seen = {}

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"files": [{"key": "m.bin", "checksum": "md5:abc"}, {"key": "o", "checksum": "md5:x"}]}

    def get(url, timeout=None):
        seen["url"] = url
        return R()
    monkeypatch.setattr(io.requests, "get", get)
    assert io.zenodo_md5("https://zenodo.org/records/15091330/", "m.bin") == "abc"
    assert seen["url"] == "https://zenodo.org/api/records/15091330"
    assert io.zenodo_md5("https://doi.org/10.5281/zenodo.123", "m.bin") == "abc"
    assert io.zenodo_md5("https://zenodo.org/records/1/", "missing") is None
    assert io.zenodo_md5("https://example.org/", "m.bin") is None

    def boom(url, timeout=None):
        raise requests.exceptions.ConnectionError("offline")
    monkeypatch.setattr(io.requests, "get", boom)
    assert io.zenodo_md5("https://zenodo.org/records/1/", "m.bin") is None


# --- fism_flare_day ------------------------------------------------------------------

WVLEN = np.linspace(0.1, 100., 23)
WVLEN[[2, 9, 13, 18]] = [1.3, 43.0, 85.55, 94.4]
RCOLS = ['1300_02', '43000_09', '85550_13', '94400_18', 'DateTime']


@pytest.fixture
def fake_sav(monkeypatch):
    """urlopen stand-in: day 1 ok, day 2 404, day 3 unreachable, day 4 timeout, day 5 ok."""
    opened = []

    class Body:
        def __init__(self, day):
            self.day = day
            self.done = False

        def read(self, n=-1):
            if self.done:
                return b""
            self.done = True
            return f"day{self.day}".encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(url, timeout=None):
        opened.append((url, timeout))
        day = int(url[-14:-11])
        if day == 2:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if day == 3:
            raise urllib.error.URLError("unreachable")
        if day == 4:
            raise TimeoutError("timed out")
        if day == 6:
            raise urllib.error.HTTPError(url, 500, "Server Error", {}, None)
        return Body(day)

    def readsav(path):
        txt = open(path, "rb").read().decode()
        day = int(txt[3:])
        jd = pd.Timestamp("2024-01-01").to_julian_date() + day - 1 + np.arange(4) / 24.
        return {"wavelength": WVLEN, "ssi": np.full((4, 23), float(day)), "jd": jd}
    monkeypatch.setattr(io, "urlopen", urlopen)
    monkeypatch.setattr(io, "readsav", readsav)
    return opened


def test_fism_flare_day(tmp_path, fake_sav, capsys):
    df = io.fism_flare_day(http_path="http://x/", data_path=str(tmp_path),
                           sdate="2024-01-01", edate="2024-01-06", rcols=RCOLS)
    assert list(df.columns) == RCOLS
    assert len(df) == 8                                  # days 1 and 5
    assert sorted(df['1300_02'].unique()) == [1., 5.]
    assert df['DateTime'].iloc[1] == pd.Timestamp("2024-01-01 01:00")
    assert all(t == io.FISM_TIMEOUT for _, t in fake_sav)
    out = capsys.readouterr().out
    assert "unreachable" in out and "timed out" in out and "HTTP 500" in out
    assert "404" not in out
    assert list(tmp_path.iterdir()) == []                # temporary files removed


def test_fism_flare_day_none_available(tmp_path, fake_sav):
    df = io.fism_flare_day(http_path="http://x/", data_path=str(tmp_path),
                           sdate="2024-01-02", edate="2024-01-02", rcols=RCOLS)
    assert df.empty and list(df.columns) == RCOLS
    assert io.fism_flare_day(http_path="http://x/", data_path=str(tmp_path),
                             sdate="2024-01-02", edate="2024-01-02").columns.tolist() == ['DateTime']


def test_fism_flare_day_local_file(tmp_path, fake_sav):
    (tmp_path / "2024").mkdir()
    (tmp_path / "2024" / "FISM_bands_2024002_v02_01.sav").write_bytes(b"day7")
    df = io.fism_flare_day(http_path="http://x/", data_path=str(tmp_path),
                           sdate="2024-01-02", edate="2024-01-02", rcols=RCOLS)
    assert (df['1300_02'] == 7.).all() and fake_sav == []


# --- omni ------------------------------------------------------------------------------

def _omni_lines(year, n=5, symh=-12):
    fill = {37: "99999", 41: "99999"}
    lines = []
    for i in range(n):
        vals = [str(year), "1", "0", str(5 * i)] + ["1.5"] * 46
        vals[37] = str(100 + i)          # AE
        vals[41] = str(symh - i)         # SYM_H
        if i == 2:
            vals[41] = fill[41]
        lines.append(" ".join(vals))
    return "\n".join(lines) + "\n"


def test_omni_local_missing_year(tmp_path, capsys):
    (tmp_path / "omni_5min2005.asc").write_text(_omni_lines(2005))
    (tmp_path / "omni_5min2006.asc").write_text(_omni_lines(2006, symh=-30))
    df = io.omni(http_path=str(tmp_path), sdate="2005-06-01", edate="2007-02-01",
                 rcols=['SYM_H index', 'AE', 'DateTime'])
    assert "omni_5min2007.asc not found" in capsys.readouterr().out
    assert len(df) == 10
    assert df['DateTime'].dtype == 'datetime64[ns]'
    assert df['DateTime'].iloc[1] == pd.Timestamp("2005-01-01 00:05")
    assert df['DateTime'].iloc[5] == pd.Timestamp("2006-01-01 00:00")
    assert np.isnan(df['SYM_H index'].iloc[2]) and df['SYM_H index'].iloc[0] == -12
    assert df['AE'].iloc[4] == 104


def test_omni_none_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.omni(http_path=str(tmp_path), sdate="2005", edate="2005")


def test_omni_url(monkeypatch):
    urls = []

    def get(url, timeout=None):
        urls.append((url, timeout))
        if "2006" in url:
            return FakeResp(status=404)
        return FakeResp(text=_omni_lines(2005))
    monkeypatch.setattr(io.requests, "get", get)
    df = io.omni(http_path="https://h/omni", sdate="2005", edate="2006", rcols=['SYM_H index', 'DateTime'])
    assert [u for u, _ in urls] == ["https://h/omni/omni_5min2005.asc", "https://h/omni/omni_5min2006.asc"]
    assert all(t == io.OMNI_TIMEOUT for _, t in urls)
    assert len(df) == 5


# --- den_fx.setup ----------------------------------------------------------------------

@pytest.fixture
def fx_setup(monkeypatch, tmp_path):
    pytest.importorskip("skops")
    pytest.importorskip("EUVpy")
    import importlib
    import mltdm
    st = importlib.import_module("mltdm.den_fx.setup")
    d = tmp_path / "new" / "data"
    monkeypatch.setitem(mltdm.c_dat, "data_dir", str(d))
    monkeypatch.setitem(mltdm.c_dat, "zenodo", "https://zenodo.org/records/42/")
    got = []

    def dl(url, filename):
        got.append(url)
        with open(filename, "wb") as f:
            f.write(url.encode())
    monkeypatch.setattr(st, "dl_file", dl)
    return st, d, got


def test_setup_downloads_missing_and_creates_dirs(fx_setup):
    st, d, got = fx_setup
    st.setup()
    assert sorted(os.listdir(d)) == sorted(["fx_den_bz2.skops", "fx_den_noAE_bz2.skops", "fx_den_feat.hdf"])
    assert got[0] == "https://zenodo.org/records/42/files/fx_den_bz2.skops"
    st.setup()
    assert len(got) == 3                       # nothing missing: nothing downloaded
    st.setup(force=True)
    assert len(got) == 6


def test_setup_verify(fx_setup, monkeypatch, capsys):
    st, d, got = fx_setup
    st.setup()
    md5 = {n: hashlib.md5(f"https://zenodo.org/records/42/files/{n}".encode()).hexdigest()
           for n in ["fx_den_bz2.skops", "fx_den_noAE_bz2.skops", "fx_den_feat.hdf"]}
    checked = []
    monkeypatch.setattr(io, "zenodo_md5", lambda url, name: checked.append(name) or md5[name])
    st.setup(verify=True)
    assert checked == ["fx_den_bz2.skops", "fx_den_noAE_bz2.skops"]    # stored feature file not checked
    md5["fx_den_noAE_bz2.skops"] = "0" * 32
    with pytest.raises(RuntimeError, match="md5 mismatch"):
        st.setup(verify=True)
