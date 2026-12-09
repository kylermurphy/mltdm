"""Offline tests of the den_apx driver readers in mltdm.io (8.6). No network."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from mltdm import io as mio

DATA = Path(__file__).parent / "data"
OMNI2 = DATA / "omni2_snippet.dat"     # 2015 DOY 12-14 (72 h); F10.7 fill on DOY 13 (natural),
                                       # Dst set to 99999 on 2015-01-13 05:00 (edited, was -7)
KYOTO = DATA / "kyoto_snippet.txt"     # real-time Dst, Dec 2026, fetched 2026-12-03 17:30 UT
F107 = DATA / "f107_snippet.csv"       # rows of CelesTrak SW-All.csv: OBS, INT, PRD, PRM


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, content=b"", status=200, url="http://fake/"):
        self.content = content
        self.status_code = status
        self.url = url
        self.headers = {"Content-Length": str(len(content))}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code}", response=self)

    def iter_lines(self):
        yield from self.content.splitlines()

    def iter_content(self, n=1):
        for i in range(0, len(self.content), n):
            yield self.content[i:i + n]


def no_network(*a, **k):
    raise AssertionError("offline test tried to use the network")


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    monkeypatch.setattr(mio.requests, "get", no_network)
    monkeypatch.setattr(mio._SESSION, "get", no_network)


# --- OMNI2 ----------------------------------------------------------------

def test_parse_omni2_columns_times_fill():
    df = mio._parse_omni2(OMNI2.read_bytes())
    assert list(df.columns) == ["DateTime", "Dst", "F107"]
    assert len(df) == 72
    assert df["DateTime"].dtype == "datetime64[ns]"
    assert df["DateTime"].iloc[0] == pd.Timestamp("2015-01-12 00:00")
    assert df["DateTime"].iloc[-1] == pd.Timestamp("2015-01-14 23:00")
    assert (df["DateTime"].diff().dropna() == pd.Timedelta("1h")).all()
    t = df.set_index("DateTime")
    # values checked by hand against the file (words 41 and 51)
    assert t.loc["2015-01-12 00:00", "Dst"] == -20
    assert t.loc["2015-01-12 00:00", "F107"] == pytest.approx(153.4)
    assert t.loc["2015-01-14 00:00", "F107"] == pytest.approx(137.2)
    # fills -> NaN
    assert np.isnan(t.loc["2015-01-13 05:00", "Dst"])
    assert t["Dst"].isna().sum() == 1
    assert t.loc["2015-01-13", "F107"].isna().all()
    assert t["F107"].isna().sum() == 24


def test_parse_omni2_str_and_subset_cols():
    df = mio._parse_omni2(OMNI2.read_text(), cols=("F107",))
    assert list(df.columns) == ["DateTime", "F107"]
    with pytest.raises(ValueError):
        mio._parse_omni2(OMNI2.read_text(), cols=("Kp",))
    with pytest.raises(ValueError):
        mio._parse_omni2("2015 1 0 1 2 3\n")


def test_omni2_hourly_local_dir(tmp_path):
    (tmp_path / "omni2_2015.dat").write_bytes(OMNI2.read_bytes())
    df = mio.omni2_hourly("2015-01-13", "2015-01-13 23:00", local_dir=tmp_path)
    assert len(df) == 24
    assert df["DateTime"].min() == pd.Timestamp("2015-01-13")
    # a missing year (2016) is skipped, not an error
    df2 = mio.omni2_hourly("2015-01-14", "2016-01-02", local_dir=tmp_path)
    assert df2["DateTime"].max() == pd.Timestamp("2015-01-14 23:00")


def test_omni2_hourly_streams(monkeypatch, tmp_path):
    calls = []

    def fake_get(url, **k):
        calls.append(url)
        assert "timeout" in k
        if url.endswith("omni2_2015.dat"):
            return FakeResponse(OMNI2.read_bytes())
        return FakeResponse(b"not found", status=404)

    monkeypatch.setattr(mio._SESSION, "get", fake_get)
    monkeypatch.chdir(tmp_path)
    df = mio.omni2_hourly("2015-01-12", "2016-01-01", http_path="http://x/omni")
    assert calls == ["http://x/omni/omni2_2015.dat", "http://x/omni/omni2_2016.dat"]
    assert len(df) == 72
    assert list(tmp_path.iterdir()) == []


def test_omni2_hourly_timeout_message(monkeypatch):
    def fake_get(url, **k):
        raise requests.exceptions.ConnectTimeout("t")

    monkeypatch.setattr(mio._SESSION, "get", fake_get)
    with pytest.raises(RuntimeError, match="local_dir"):
        mio.omni2_hourly("2015-01-01", "2015-01-02", http_path="http://x/")


# --- Kyoto ----------------------------------------------------------------

def test_kyoto_dst_rt(monkeypatch):
    calls = []

    def fake_get(url, **k):
        calls.append(url)
        if url.endswith("202612/dst2612.for.request"):
            return FakeResponse(KYOTO.read_bytes())
        return FakeResponse(b"Forbidden", status=403)

    monkeypatch.setattr(mio._SESSION, "get", fake_get)
    df = mio.kyoto_dst_rt("2026-11-30", "2026-12-31 23:00", base_url="http://k/rt")
    assert calls == ["http://k/rt/202611/dst2611.for.request",
                     "http://k/rt/202612/dst2612.for.request"]  # 2611 403 -> skipped
    assert list(df.columns) == ["DateTime", "Dst"]
    assert df["DateTime"].dtype == "datetime64[ns]" and df["Dst"].dtype == "float64"
    assert len(df) == 31 * 24
    t = df.set_index("DateTime")["Dst"]
    # first value of the month: Kyoto hour "1" (00-01 UT) labelled 00:00
    assert t["2026-12-01 00:00"] == -4
    assert t["2026-12-02 05:00"] == 23
    assert t["2026-12-03 17:00"] == -14
    # 9999 fill (rest of the 3rd, future days) -> NaN
    assert np.isnan(t["2026-12-03 18:00"])
    assert t["2026-12-04":].isna().all()
    assert t.notna().sum() == 2 * 24 + 18


def test_kyoto_dst_rt_range(monkeypatch):
    monkeypatch.setattr(mio._SESSION, "get", lambda url, **k: FakeResponse(KYOTO.read_bytes()))
    df = mio.kyoto_dst_rt("2026-12-02 03:00", "2026-12-02 06:00", base_url="http://k/rt/")
    assert df["Dst"].tolist() == [10, 23, 23, 16]


def test_kyoto_bad_month_skipped(monkeypatch, capsys):
    def fake_get(url, **k):
        if url.endswith("202612/dst2612.for.request"):
            return FakeResponse(KYOTO.read_bytes())
        return FakeResponse(b"oops", status=503)        # after the session's retries

    monkeypatch.setattr(mio._SESSION, "get", fake_get)
    df = mio.kyoto_dst_rt("2026-11-30", "2026-12-31 23:00", base_url="http://k/rt")
    assert len(df) == 31 * 24 and df["Dst"].notna().sum() == 2 * 24 + 18
    assert "dst2611.for.request failed" in capsys.readouterr().out


def test_kyoto_all_months_fail_raises(monkeypatch):
    monkeypatch.setattr(mio._SESSION, "get", lambda url, **k: FakeResponse(b"x", status=500))
    with pytest.raises(requests.exceptions.HTTPError):
        mio.kyoto_dst_rt("2026-11-30", "2026-12-31", base_url="http://k/rt")

    def down(url, **k):
        raise requests.exceptions.ConnectTimeout("t")
    monkeypatch.setattr(mio._SESSION, "get", down)
    with pytest.raises(RuntimeError, match=r"Could not reach http://k/rt/202611"):
        mio.kyoto_dst_rt("2026-11-30", "2026-12-31", base_url="http://k/rt")


def test_kyoto_empty_file_is_no_data(monkeypatch, capsys):
    monkeypatch.setattr(mio._SESSION, "get", lambda url, **k: FakeResponse(b"\n\n"))
    df = mio.kyoto_dst_rt("2026-12-01", "2026-12-02", base_url="http://k/rt")
    assert df.empty and list(df.columns) == ["DateTime", "Dst"]
    assert "holds no data" in capsys.readouterr().out


def test_stream_kyoto_dst_unchanged_for_den_fx(monkeypatch):
    """den_fx calls stream_kyoto_dst(url): plain requests.get, same timeout, same errors."""
    seen = {}

    def fake_get(url, **k):
        seen.update(k)
        return FakeResponse(KYOTO.read_bytes())
    monkeypatch.setattr(mio.requests, "get", fake_get)
    df = mio.stream_kyoto_dst("http://k/x")
    assert list(df.columns) == ["DateTime", "DST"] and len(df) == 31 * 24
    assert seen["timeout"] == mio._TIMEOUT == 30 and seen["stream"] is True
    monkeypatch.setattr(mio.requests, "get", lambda url, **k: FakeResponse(b""))
    with pytest.raises(ValueError):                      # as before: nothing to concatenate
        mio.stream_kyoto_dst("http://k/x")


def test_session_retry_config():
    a = mio._SESSION.get_adapter("https://x/")
    r = a.max_retries
    assert r.total == 3 and r.backoff_factor == 1
    assert set(r.status_forcelist) == {500, 502, 503, 504}
    assert set(r.allowed_methods) == {"GET", "HEAD"}
    assert mio._SESSION.get_adapter("http://x/").max_retries.total == 3


def test_5xx_is_retried(monkeypatch):
    """A local server answers 503 twice, then the file: the reader gets the data."""
    import http.server
    import threading

    hits = []
    body = OMNI2.read_bytes()

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            if len(hits) <= 2:
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.delattr(mio._SESSION, "get")         # the real session (with retries)
        monkeypatch.setattr(mio._SESSION.get_adapter("http://").max_retries, "backoff_factor", 0)
        df = mio.omni2_hourly("2015-01-12", "2015-01-14 23:00",
                              http_path=f"http://127.0.0.1:{srv.server_port}/omni/")
    finally:
        srv.shutdown()
        srv.server_close()
    assert len(hits) == 3 and len(df) == 72


# --- F10.7 ----------------------------------------------------------------

def test_parse_celestrak_observed_only():
    df = mio._parse_celestrak_sw(F107.read_bytes())
    assert list(df.columns) == ["Date", "F107", "type"]
    assert (df["type"] == "OBS").all()
    assert len(df) == 4 + 7  # 1957 OBS rows + 2026-11-26..12-02
    assert pd.Timestamp("1957-12-25") not in set(df["Date"])  # INT excluded
    assert df["Date"].max() == pd.Timestamp("2026-12-02")      # PRD/PRM excluded
    t = df.set_index("Date")["F107"]
    assert t["2026-12-02"] == pytest.approx(110.5)             # F10.7_ADJ
    obs = mio._parse_celestrak_sw(F107.read_text(), col="F10.7_OBS").set_index("Date")["F107"]
    assert obs["2026-12-02"] == pytest.approx(113.7)


def test_f107_recent(monkeypatch, tmp_path):
    monkeypatch.setattr(mio._SESSION, "get", lambda url, **k: FakeResponse(F107.read_bytes()))
    monkeypatch.chdir(tmp_path)
    df = mio.f107_recent("2026-11-28", "2026-12-31", url="http://c/SW-All.csv")
    assert df["Date"].tolist() == list(pd.date_range("2026-11-28", "2026-12-02"))
    assert df["Date"].dtype == "datetime64[ns]" and df["F107"].dtype == "float64"
    assert (df["type"] == "OBS").all()
    assert list(tmp_path.iterdir()) == []
