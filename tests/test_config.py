"""mltdm.config: packaged defaults overlaid with ~/mltdm.yaml; error paths; Zenodo resolve.

HOME is redirected to a temporary folder (the real ~/mltdm.yaml is never read
or written) and requests.get is replaced (no network).
"""
import importlib
from pathlib import Path

import pytest
import requests
import yaml

import mltdm
cfg = importlib.import_module("mltdm.config")      # mltdm.config is the class (mltdm/__init__)

PKG = (Path(mltdm.__file__).parent / "mltdm.yaml").resolve()


class _Resp:
    def __init__(self, url, status=200):
        self.url, self.status_code = url, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} error")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(cfg.requests, "get",
                        lambda url, timeout=None: _Resp("https://zenodo.org/records/123"))
    return tmp_path


def _pkg():
    with open(PKG) as f:
        return yaml.safe_load(f)


def test_package_only(home, capsys):
    c = cfg.config()
    assert c.yaml == str(PKG) and c.files == [str(PKG)]
    exp = _pkg()
    exp["zenodo"] = "https://zenodo.org/records/123/"
    assert c.dat == exp
    assert "missing required variables" not in capsys.readouterr().out


def test_user_file_overlays_package(home, capsys):
    (home / "mltdm.yaml").write_text("data_dir: X:/mydata\nmy_key: 1\n")
    c = cfg.config()
    assert c.yaml == str(home / "mltdm.yaml") and c.files == [str(PKG), str(home / "mltdm.yaml")]
    pkg = _pkg()
    assert c.dat["data_dir"] == "X:/mydata" and c.dat["my_key"] == 1
    assert c.dat["fx_m"] == pkg["fx_m"] and c.dat["apx_feat"] == pkg["apx_feat"]
    assert "missing required variables" not in capsys.readouterr().out


def test_missing_keys_banner_lists_only_keys_missing_from_both(home, monkeypatch, capsys):
    pkg = home / "pkg.yaml"
    pkg.write_text("data_dir: D:/x\nfx_m: a\n")
    user = home / "mltdm.yaml"
    user.write_text("fxnoAE_m: b\n")
    monkeypatch.setattr(cfg.config, "_files", staticmethod(lambda: (user, pkg)))
    c = cfg.config()
    assert c.dat == {"data_dir": "D:/x", "fx_m": "a", "fxnoAE_m": "b"}
    out = capsys.readouterr().out
    listed = [ln.strip() for ln in out.split("Missing variables are:")[1].splitlines() if ln.strip()]
    assert set(listed) == set(cfg.REQ_KEYS) - {"data_dir", "fx_m", "fxnoAE_m"}


def test_bad_user_yaml_falls_back(home, capsys):
    (home / "mltdm.yaml").write_text("data_dir: [unclosed\n  : :\n")
    c = cfg.config()
    out = capsys.readouterr().out
    assert "Could not read" in out
    assert c.dat["data_dir"] == _pkg()["data_dir"]


def test_non_mapping_user_yaml_ignored(home, capsys):
    (home / "mltdm.yaml").write_text("- a\n- b\n")
    c = cfg.config()
    assert "ignored" in capsys.readouterr().out
    assert c.dat["data_dir"] == _pkg()["data_dir"]
    (home / "mltdm.yaml").write_text("")                        # empty file
    assert cfg.config().dat["data_dir"] == _pkg()["data_dir"]


def test_no_config_file(home, monkeypatch, capsys):
    monkeypatch.setattr(cfg.config, "_files",
                        staticmethod(lambda: (home / "none1.yaml", home / "none2.yaml")))
    c = cfg.config()
    assert c.yaml is None and c.dat == {} and c.files == []
    assert "No mltdm configuration file found" in capsys.readouterr().out


@pytest.mark.parametrize("exc", [None, requests.exceptions.ConnectionError("offline")])
def test_zenodo_http_error_or_offline_keeps_link(home, monkeypatch, capsys, exc):
    def get(url, timeout=None):
        if exc is not None:
            raise exc
        return _Resp(url + "/broken", status=503)
    monkeypatch.setattr(cfg.requests, "get", get)
    c = cfg.config()
    assert c.dat["zenodo"] == _pkg()["zenodo"].rstrip("/") + "/"
    assert "Could not resolve" in capsys.readouterr().out


def test_den_apx_setup_hint_never_raises(capsys):
    import mltdm.den_apx as den_apx
    for bad in ({}, {"data_dir": None}, {"data_dir": "Z:/x", "apx_model_dir": 3}):
        assert den_apx._safe_setup_hint(bad) is False               # must not raise
    assert "could not check" in capsys.readouterr().out


def test_den_apx_import_with_broken_config(monkeypatch, capsys):
    import mltdm.den_apx as den_apx
    monkeypatch.setattr(mltdm, "c_dat", {})                         # no data_dir
    importlib.reload(den_apx)                                       # import-time hint
    assert "could not check" in capsys.readouterr().out
    monkeypatch.undo()
    importlib.reload(den_apx)
