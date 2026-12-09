"""den_apx.setup() and the package's setup hint (offline, synthetic archives)."""
import hashlib
import importlib
import io as _io
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

import mltdm
import mltdm.den_apx as den_apx
from mltdm.den_apx import apx_feat as af
from mltdm.den_apx import apx_model as am

# the module (den_apx.setup is the function)
su = importlib.import_module("mltdm.den_apx.setup")


# ─────────────────────────────────────────────────────────────────────────────
# synthetic archive
# ─────────────────────────────────────────────────────────────────────────────
def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tree(root):
    """{relative path: sha256} of every file under root."""
    return {p.relative_to(root).as_posix(): _sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _make_store(path, seed=0):
    """A small, valid feature store from synthetic raw series (apx_feat helpers)."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2020-01-01", "2020-03-31 23:00", freq="h")
    days = pd.date_range("2020-01-01", "2020-03-31", freq="D")
    rd = pd.DataFrame({"DateTime": hours.astype("datetime64[ns]"),
                       "Dst": rng.normal(-10, 10, len(hours)).round().astype("float32"),
                       "src": "omni2"})
    rf = pd.DataFrame({"Date": days.astype("datetime64[ns]"),
                       "F107": (100 + rng.normal(0, 5, len(days))).round(1).astype("float32"),
                       "src": "omni2"})
    rd["src"] = rd["src"].astype(object)
    rf["src"] = rf["src"].astype(object)
    drv = af.drivers_from_raw(rd, rf)
    af._write_store(path, rd, rf, drv, af._meta(rd, rf, drv, hours[0], hours[-1]))
    return path


def make_archive(dirpath, horizons=(0, 48), commit="abc123", feat=True, corrupt=None, seed=0,
                 name="apx_model.tar.gz"):
    """Build a tiny archive with the package_apx layout in ``dirpath``; return its path.

    ``corrupt``: relative path of a file whose content is changed after SHA256SUMS is written.
    """
    stage = dirpath / f"stage_{name}"
    root = stage / "apx_model"
    for h in horizons:
        hd = root / f"h{h:02d}"
        (hd / "shape00").mkdir(parents=True)
        (hd / "manifest.json").write_text(json.dumps({"horizon_h": h, "seed": seed}))
        (hd / "full_pca.npz").write_bytes(bytes([h, seed]) * 100)
        (hd / "shape00" / "o_frac_coef00.ubj").write_bytes(b"ubj" + bytes([h, seed]))
    ver = {"model": "OH_sur", "model_format": "ubj", "horizons_h": list(horizons),
           "ref": {"artifacts_git_commit": commit}, "seed": seed}
    (root / "VERSION.json").write_text(json.dumps(ver))
    if feat:
        _make_store(stage / "apx_feat.hdf", seed)
    rels = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
    with open(stage / "SHA256SUMS", "w", newline="\n") as f:
        for rel in rels:
            f.write(f"{_sha(stage / rel)}  {rel}\n")
    if corrupt:
        with open(stage / corrupt, "ab") as f:
            f.write(b"x")
    out = dirpath / name
    with tarfile.open(out, "w:gz") as tar:
        for top in ["apx_model", "apx_feat.hdf", "SHA256SUMS"]:
            if (stage / top).exists():
                tar.add(stage / top, arcname=top)
    return out


@pytest.fixture
def env(tmp_path, monkeypatch):
    """data_dir -> tmp_path/data; update_feat stubbed (records calls)."""
    data = tmp_path / "data"
    monkeypatch.setitem(mltdm.c_dat, "data_dir", str(data))
    monkeypatch.setitem(mltdm.c_dat, "apx_model_dir", "apx_model")
    monkeypatch.setitem(mltdm.c_dat, "apx_feat", "apx_feat.hdf")
    calls = []
    monkeypatch.setattr(af, "update_feat", lambda **kw: calls.append(kw) or {})
    arch_dir = tmp_path / "arch"
    arch_dir.mkdir()
    dl_calls = []

    def store_404(path=None, force=False):              # the store is not on Zenodo (yet)
        dl_calls.append({"path": path, "force": force})
        raise FileNotFoundError("apx_feat.hdf is not in the Zenodo record (HTTP 404; simulated)")
    monkeypatch.setattr(af, "download_feat", store_404)

    class E:
        pass
    e = E()
    e.data, e.mdir, e.feat, e.calls, e.arch_dir = data, data / "apx_model", data / "apx_feat.hdf", \
        calls, arch_dir
    e.dl_calls = dl_calls
    return e


def _leftovers(data):
    return [p.name for p in data.iterdir() if p.name.startswith(".apx_setup_") or p.name.endswith(".old")]


# ─────────────────────────────────────────────────────────────────────────────
# tests
# ─────────────────────────────────────────────────────────────────────────────
def test_install_subset_merge_and_idempotent(env, monkeypatch, capsys):
    arch = make_archive(env.arch_dir, horizons=(0, 6, 48))

    den_apx.setup(horizons=[48], archive=arch)
    assert sorted(p.name for p in env.mdir.iterdir()) == ["VERSION.json", "h48"]
    assert (env.mdir / "h48" / "shape00" / "o_frac_coef00.ubj").is_file()
    assert env.feat.is_file() and af.read_meta(env.feat)["n_drivers"] > 0
    assert len(env.calls) == 1 and env.calls[0]["path"] == env.feat
    assert arch.is_file()                                   # a local archive is never deleted
    assert _leftovers(env.data) == []
    out = capsys.readouterr().out
    assert "Setup Complete" in out and "Installed the driver-feature store" in out

    # second call adds a horizon, keeps h48
    den_apx.setup(horizons=0, archive=arch)
    assert sorted(p.name for p in env.mdir.iterdir()) == ["VERSION.json", "h00", "h48"]
    assert "Keeping the existing driver-feature store" in capsys.readouterr().out

    # third call: nothing to do, no extraction, no download
    def boom(*a, **k):
        raise AssertionError("must not extract/download")
    monkeypatch.setattr(su, "_extract", boom)
    monkeypatch.setattr(su, "dl_file", boom)
    before = _tree(env.data)
    den_apx.setup(horizons=[0, 48])
    out = capsys.readouterr().out
    assert "already installed" in out and "Setup Complete" in out
    assert _tree(env.data) == before


def test_all_horizons_default_and_validation(env):
    with pytest.raises(ValueError, match="not trained"):
        den_apx.setup(horizons=[5], archive="unused")
    with pytest.raises(ValueError, match="not an integer"):
        den_apx.setup(horizons=[1.5], archive="unused")
    arch = make_archive(env.arch_dir, horizons=(0, 48))
    with pytest.raises(RuntimeError, match=r"horizons \[6\] are not in the archive"):
        den_apx.setup(horizons=[6], archive=arch)
    assert not env.mdir.exists() and _leftovers(env.data) == []
    with pytest.raises(RuntimeError, match="not in the archive"):     # None = all 11
        den_apx.setup(archive=arch)


def test_checksum_mismatch_leaves_install_untouched(env):
    good = make_archive(env.arch_dir, horizons=(0, 48))
    den_apx.setup(horizons=[0, 48], archive=good)
    before = _tree(env.data)
    for corrupt in ("apx_model/h00/full_pca.npz", "apx_feat.hdf"):
        bad = make_archive(env.arch_dir, horizons=(0, 48), corrupt=corrupt, seed=1,
                           name=f"bad{len(corrupt)}.tar.gz")
        with pytest.raises(RuntimeError, match="verification FAILED"):
            den_apx.setup(horizons=[0, 48], archive=bad, force=True)
        assert _tree(env.data) == before
        assert _leftovers(env.data) == []
    # a file not listed in SHA256SUMS is also an error
    bad = make_archive(env.arch_dir, horizons=(0,), seed=2, name="extra.tar.gz")
    with tarfile.open(bad, "r:gz") as t:
        names = t.getnames()
    stage = env.arch_dir / "stage_extra.tar.gz"
    (stage / "apx_model" / "h00" / "stray.txt").write_text("x")
    with tarfile.open(bad, "w:gz") as tar:
        for top in ["apx_model", "apx_feat.hdf", "SHA256SUMS"]:
            tar.add(stage / top, arcname=top)
    assert "apx_model/h00/full_pca.npz" in names
    with pytest.raises(RuntimeError, match="not listed"):
        den_apx.setup(horizons=[0], archive=bad, force=True)
    assert _tree(env.data) == before


def test_store_kept_unless_force(env):
    a1 = make_archive(env.arch_dir, horizons=(0,), seed=0, name="a1.tar.gz")
    a2 = make_archive(env.arch_dir, horizons=(0,), seed=3, name="a2.tar.gz")
    den_apx.setup(horizons=[0], archive=a1)
    env.feat.write_bytes(b"local store")                 # stands for a locally updated store

    den_apx.setup(horizons=[0], archive=a2, force=True)  # force: replace, back up the old one
    bak = env.feat.with_name("apx_feat.hdf.bak")
    assert bak.read_bytes() == b"local store"
    assert _sha(env.feat) == _sha(env.arch_dir / "stage_a2.tar.gz" / "apx_feat.hdf")
    assert json.loads((env.mdir / "VERSION.json").read_text())["seed"] == 3

    # not force (h00 missing -> install runs), existing store kept
    env.feat.write_bytes(b"local store 2")
    (env.mdir / "h00" / "manifest.json").unlink()
    den_apx.setup(horizons=[0], archive=a1)
    assert env.feat.read_bytes() == b"local store 2"
    assert len(env.calls) == 3


def test_force_drops_other_horizons_and_different_build_not_merged(env):
    den_apx.setup(horizons=[0, 48], archive=make_archive(env.arch_dir, horizons=(0, 48), name="a.tar.gz"))
    den_apx.setup(horizons=[6], force=True,
                  archive=make_archive(env.arch_dir, horizons=(6,), name="b.tar.gz"))
    assert sorted(p.name for p in env.mdir.iterdir()) == ["VERSION.json", "h06"]
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,), commit="other",
                                                      name="c.tar.gz"))
    assert sorted(p.name for p in env.mdir.iterdir()) == ["VERSION.json", "h00"]


def test_archive_without_store(env, capsys):
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,), feat=False))
    assert not env.feat.exists() and env.calls == []
    assert "built from OMNI2" in capsys.readouterr().out


def test_download_path_deletes_archive_and_checks_md5(env, monkeypatch, capsys):
    src = make_archive(env.arch_dir, horizons=(0,))
    monkeypatch.setitem(mltdm.c_dat, "zenodo", "https://zenodo.org/records/123/")
    got = {}

    def fake_dl(url, filename):
        got["url"] = url
        import shutil
        shutil.copy(src, filename)
    monkeypatch.setattr(su, "dl_file", fake_dl)
    md5 = hashlib.md5(src.read_bytes()).hexdigest()
    monkeypatch.setattr(su, "_zenodo_md5", lambda z, n: md5)
    den_apx.setup(horizons=[0])
    assert got["url"] == "https://zenodo.org/records/123/files/apx_model.tar.gz"
    assert not (env.data / "apx_model.tar.gz").exists()
    assert not list(env.data.glob("*.part"))
    assert "md5 matches" in capsys.readouterr().out

    # md5 mismatch: raises, the existing install is untouched, the download is removed
    before = _tree(env.data)
    monkeypatch.setattr(su, "_zenodo_md5", lambda z, n: "0" * 32)
    with pytest.raises(RuntimeError, match="md5"):
        den_apx.setup(horizons=[0], force=True, keep_archive=True)
    assert _tree(env.data) == before

    # keep_archive keeps the download; Zenodo API unavailable is not an error
    monkeypatch.setattr(su, "_zenodo_md5", lambda z, n: None)
    den_apx.setup(horizons=[0], force=True, keep_archive=True)
    assert (env.data / "apx_model.tar.gz").is_file()


def test_clear_cache_called(env, monkeypatch):
    n = []
    monkeypatch.setattr(am, "clear_cache", lambda: n.append(1))
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,)))
    assert n == [1]


def test_update_feat_network_error_is_not_fatal(env, monkeypatch, capsys):
    def down(**kw):
        raise RuntimeError("Could not reach https://spdf.gsfc.nasa.gov (ConnectTimeout)")
    monkeypatch.setattr(af, "update_feat", down)
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,)))
    out = capsys.readouterr().out
    assert "could not update" in out and out.rstrip().endswith("Setup Complete")


# ─────────────────────────────────────────────────────────────────────────────
# __init__ setup hint
# ─────────────────────────────────────────────────────────────────────────────
def test_setup_hint(tmp_path, capsys):
    c = {"data_dir": str(tmp_path)}
    assert den_apx._setup_hint(c) is True
    out = capsys.readouterr().out
    assert "den_apx.setup()" in out and "archive=" in out
    assert "VERSION.json" in out and "apx_feat.hdf" in out

    (tmp_path / "apx_model").mkdir()
    (tmp_path / "apx_model" / "VERSION.json").write_text("{}")
    assert den_apx.missing_files(c) == [tmp_path / "apx_feat.hdf"]
    (tmp_path / "apx_feat.hdf").write_bytes(b"")
    assert den_apx._setup_hint(c) is False
    assert capsys.readouterr().out == ""


def test_import_prints_hint_when_files_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(mltdm.c_dat, "data_dir", str(tmp_path))
    importlib.reload(den_apx)
    assert "den_apx.setup()" in capsys.readouterr().out
    monkeypatch.undo()
    importlib.reload(den_apx)                     # restore the package as imported normally


# ─────────────────────────────────────────────────────────────────────────────
# robustness (review batch B)
# ─────────────────────────────────────────────────────────────────────────────
def _retar(stage, out, dot=False, extra=()):
    """Re-pack a make_archive stage folder; ``dot``: members as './...' plus a '.' entry;
    ``extra``: (member name, bytes) added as regular files."""
    with tarfile.open(out, "w:gz") as tar:
        if dot:
            tar.add(stage, arcname=".", filter=lambda ti: None if ti.name.startswith("./stage") else ti)
        else:
            for top in ["apx_model", "apx_feat.hdf", "SHA256SUMS"]:
                if (stage / top).exists():
                    tar.add(stage / top, arcname=top)
        for name, data in extra:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tar.addfile(ti, _io.BytesIO(data))
    return out


@pytest.fixture
def zen(env, monkeypatch):
    """Zenodo download path with a fake dl_file serving ``zen.src``; md5 from the 'API'."""
    monkeypatch.setitem(mltdm.c_dat, "zenodo", "https://zenodo.org/records/123/")
    z = type("Z", (), {})()
    z.src = make_archive(env.arch_dir, horizons=(0, 48), name="src.tar.gz")
    z.dl = []
    z.md5 = lambda: hashlib.md5(z.src.read_bytes()).hexdigest()

    def fake_dl(url, filename):
        z.dl.append(url)
        shutil.copy(z.src, filename)
    monkeypatch.setattr(su, "dl_file", fake_dl)
    monkeypatch.setattr(su, "_zenodo_md5", lambda r, n: z.md5())
    return z


def test_numpy_and_string_horizons(env):
    arch = make_archive(env.arch_dir, horizons=(0, 6, 48))
    den_apx.setup(horizons=np.int64(48), archive=arch)
    den_apx.setup(horizons=np.array([0, 48]), archive=arch)
    den_apx.setup(horizons=np.array(6), archive=arch)
    den_apx.setup(horizons="6", archive=arch)               # same set as load_horizon('6')
    assert sorted(p.name for p in env.mdir.iterdir()) == ["VERSION.json", "h00", "h06", "h48"]
    assert su._check_horizons({48, np.int32(0)}) == [0, 48]
    assert am._check_horizon("6") == su._check_horizons("6")[0]
    for bad in (np.array([[6]]), "6.0", 6.5):
        with pytest.raises(ValueError):
            su._check_horizons(bad)


def test_dot_members_extract(env):
    make_archive(env.arch_dir, horizons=(0,), name="d.tar.gz")
    arch = _retar(env.arch_dir / "stage_d.tar.gz", env.arch_dir / "dot.tar.gz", dot=True)
    with tarfile.open(arch) as t:
        assert "." in t.getnames() and "./apx_model/h00/manifest.json" in t.getnames()
    den_apx.setup(horizons=[0], archive=arch)
    assert (env.mdir / "h00" / "manifest.json").is_file()


@pytest.mark.parametrize("member", ["apx_model\\h00\\evil.txt", "C:/evil.txt", "C:evil.txt",
                                    "apx_model/h00/a:b"])
def test_unsafe_member_names_rejected(env, member):
    make_archive(env.arch_dir, horizons=(0,), name="u.tar.gz")
    arch = _retar(env.arch_dir / "stage_u.tar.gz", env.arch_dir / "unsafe.tar.gz", extra=[(member, b"x")])
    with pytest.raises(RuntimeError, match="unsafe"):
        den_apx.setup(horizons=[0], archive=arch)
    assert not env.mdir.exists() and _leftovers(env.data) == []


def test_malformed_sums_line(env):
    make_archive(env.arch_dir, horizons=(0,), name="m.tar.gz")
    stage = env.arch_dir / "stage_m.tar.gz"
    with open(stage / "SHA256SUMS", "a") as f:
        f.write("justonetoken\n")
    with pytest.raises(RuntimeError, match="malformed SHA256SUMS"):
        den_apx.setup(horizons=[0], archive=_retar(stage, env.arch_dir / "mal.tar.gz"))


def test_disk_space_check(env, monkeypatch):
    arch = make_archive(env.arch_dir, horizons=(0,))
    real = shutil.disk_usage
    monkeypatch.setattr(su.shutil, "disk_usage",
                        lambda p: real(p)._replace(free=su._DISK_MARGIN + 100))
    with pytest.raises(OSError, match="not enough free disk space"):
        den_apx.setup(horizons=[0], archive=arch)
    assert not env.mdir.exists() and _leftovers(env.data) == []
    assert arch.is_file()


def test_stale_temp_cleanup(env):
    env.data.mkdir(parents=True)
    stale, fresh = env.data / ".apx_setup_stale", env.data / ".apx_setup_fresh"
    for p in (stale, fresh):
        (p / "apx_model").mkdir(parents=True)
    old = time.time() - 2 * 3600
    os.utime(stale, (old, old))
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,)))
    assert not stale.exists() and fresh.exists()


def test_temp_dir_next_to_model_dir(env, monkeypatch, tmp_path):
    other = tmp_path / "elsewhere"
    monkeypatch.setitem(mltdm.c_dat, "apx_model_dir", str(other / "apx_model"))
    seen = []
    real = su.tempfile.mkdtemp

    def spy(*a, **k):
        seen.append(Path(k["dir"]))
        return real(*a, **k)
    monkeypatch.setattr(su.tempfile, "mkdtemp", spy)
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,)))
    assert seen == [other] and (other / "apx_model" / "h00" / "manifest.json").is_file()
    assert env.feat.is_file()                             # the store still goes to data_dir


def _flaky_replace(monkeypatch, fails, when):
    """os.replace in setup raises PermissionError ``fails`` times for calls where when(src, dst)."""
    real = os.replace
    n = {"fail": 0, "calls": 0}

    def rep(src, dst):
        if when(Path(src), Path(dst)):
            n["calls"] += 1
            if n["fail"] < fails:
                n["fail"] += 1
                raise PermissionError(13, "in use", str(src))
        return real(src, dst)
    monkeypatch.setattr(su.os, "replace", rep)
    monkeypatch.setattr(su, "_REPLACE_WAIT_S", 0)
    return n


def test_swap_permission_error_retried(env, monkeypatch):
    arch = make_archive(env.arch_dir, horizons=(0, 48))
    den_apx.setup(horizons=[48], archive=arch)
    n = _flaky_replace(monkeypatch, 2, lambda s, d: d == env.mdir and s.name == "apx_model")
    den_apx.setup(horizons=[0], archive=arch)
    assert n["fail"] == 2
    assert sorted(p.name for p in env.mdir.iterdir()) == ["VERSION.json", "h00", "h48"]
    assert _leftovers(env.data) == []


def test_swap_permission_error_rolls_back(env, monkeypatch):
    arch = make_archive(env.arch_dir, horizons=(0, 6, 48))
    den_apx.setup(horizons=[0, 48], archive=arch)
    before = _tree(env.data)
    _flaky_replace(monkeypatch, 99, lambda s, d: d == env.mdir and s.parent.name.startswith(".apx_setup_"))
    with pytest.raises(PermissionError, match="Close programs using"):
        den_apx.setup(horizons=[6], archive=arch)
    assert _tree(env.data) == before                       # h00, h48 back in place, nothing lost
    assert _leftovers(env.data) == []


def test_old_dir_recovered(env, capsys):
    arch = make_archive(env.arch_dir, horizons=(0,))
    den_apx.setup(horizons=[0], archive=arch)
    before = _tree(env.mdir)
    os.replace(env.mdir, env.mdir.with_name("apx_model.old"))   # as left by a failed swap
    den_apx.setup(horizons=[0])                                  # no archive needed: recovered
    out = capsys.readouterr().out
    assert "Restoring" in out and "already installed" in out
    assert _tree(env.mdir) == before and _leftovers(env.data) == []


def test_download_kept_after_other_failure_and_reused(env, zen, monkeypatch, capsys):
    def broken_swap(*a):
        raise OSError("disk went away")
    real_swap = su._swap_in
    monkeypatch.setattr(su, "_swap_in", broken_swap)
    with pytest.raises(OSError, match="disk went away"):
        den_apx.setup(horizons=[0])
    kept = env.data / "apx_model.tar.gz"
    assert kept.is_file() and "kept as" in capsys.readouterr().out
    assert not list(env.data.glob("*.part")) and len(zen.dl) == 1

    monkeypatch.setattr(su, "_swap_in", real_swap)
    den_apx.setup(horizons=[0])                           # reuses it: md5 matches, no download
    assert len(zen.dl) == 1 and "Reusing the existing" in capsys.readouterr().out
    assert (env.mdir / "h00" / "manifest.json").is_file() and not kept.exists()


def test_reuse_without_zenodo_api_and_corrupt_reuse(env, zen, monkeypatch, capsys):
    kept = env.data / "apx_model.tar.gz"
    env.data.mkdir(parents=True)
    shutil.copy(zen.src, kept)
    monkeypatch.setattr(su, "_zenodo_md5", lambda r, n: None)   # API unreachable
    den_apx.setup(horizons=[0], keep_archive=True)
    assert zen.dl == [] and "checked against its SHA256SUMS" in capsys.readouterr().out
    # a stale copy that fails verification is deleted, the install is untouched
    before = _tree(env.mdir)
    bad = make_archive(env.arch_dir, horizons=(0,), corrupt="apx_model/h00/full_pca.npz", seed=5,
                       name="bad.tar.gz")
    shutil.copy(bad, kept)
    with pytest.raises(RuntimeError, match="verification FAILED"):
        den_apx.setup(horizons=[0], force=True)
    assert not kept.exists() and _tree(env.mdir) == before and zen.dl == []


def test_reuse_md5_mismatch_redownloads(env, zen, capsys):
    env.data.mkdir(parents=True)
    (env.data / "apx_model.tar.gz").write_bytes(b"truncated")
    den_apx.setup(horizons=[0])
    assert len(zen.dl) == 1 and "downloading again" in capsys.readouterr().out


def test_missing_on_zenodo_404(env, zen, monkeypatch):
    def dl_404(url, filename):
        Path(filename).write_bytes(b"partial")
        r = requests.Response()
        r.status_code = 404
        raise requests.exceptions.HTTPError("404 Client Error", response=r)
    monkeypatch.setattr(su, "dl_file", dl_404)
    with pytest.raises(FileNotFoundError,
                       match=r"apx_model.tar.gz is not in Zenodo record https://zenodo.org/records/123/; "
                             r"use setup\(archive=\.\.\.\)"):
        den_apx.setup(horizons=[0])
    assert not list(env.data.glob("*.part")) and not (env.data / "apx_model.tar.gz").exists()


def test_unresolved_doi_is_resolved(env, zen, monkeypatch):
    monkeypatch.setitem(mltdm.c_dat, "zenodo", "https://doi.org/10.5281/zenodo.15091330/")

    class R:
        def __init__(self, status, url):
            self.status_code, self.url = status, url

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    seen = []
    monkeypatch.setattr(su.requests, "get", lambda url, **k: seen.append(url) or R(200, "https://zenodo.org/records/999"))
    den_apx.setup(horizons=[0])
    assert zen.dl == ["https://zenodo.org/records/999/files/apx_model.tar.gz"]
    assert seen == ["https://doi.org/10.5281/zenodo.15091330/"]
    assert mltdm.c_dat["zenodo"] == "https://zenodo.org/records/999/"

    monkeypatch.setitem(mltdm.c_dat, "zenodo", "https://doi.org/10.5281/zenodo.1")
    monkeypatch.setattr(su.requests, "get", lambda url, **k: R(404, url))
    with pytest.raises(RuntimeError, match=r"HTTP 404.*setup\(archive=\.\.\.\)"):
        den_apx.setup(horizons=[0], force=True)

    def offline(url, **k):
        raise requests.exceptions.ConnectionError("offline")
    monkeypatch.setattr(su.requests, "get", offline)
    with pytest.raises(RuntimeError, match="Could not resolve the Zenodo record"):
        den_apx.setup(horizons=[0], force=True)


def test_store_only_missing_no_model_download(env, monkeypatch, capsys):
    """Models complete, store missing: only the store is downloaded (here: 404 -> hint)."""
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,), feat=False))
    capsys.readouterr()
    n_dl = len(env.dl_calls)

    def boom(*a, **k):
        raise AssertionError("must not download/extract the model archive")
    monkeypatch.setattr(su, "dl_file", boom)
    monkeypatch.setattr(su, "_extract", boom)
    before = _tree(env.data)
    den_apx.setup(horizons=[0])
    out = capsys.readouterr().out
    assert "no model download needed" in out and "downloading only the store" in out
    assert "HTTP 404" in out and "build_feat()" in out and "Setup Complete" in out
    assert len(env.dl_calls) == n_dl + 1 and env.dl_calls[-1]["path"] == env.feat
    assert _tree(env.data) == before and env.calls == []


# ─────────────────────────────────────────────────────────────────────────────
# the store as a separate Zenodo file
# ─────────────────────────────────────────────────────────────────────────────
def _fake_store_download(env, monkeypatch, seed=7):
    """download_feat stub that installs a synthetic store (as a successful Zenodo download)."""
    src = _make_store(env.arch_dir / f"zenodo_store_{seed}.hdf", seed)

    def dl(path=None, force=False):
        env.dl_calls.append({"path": path, "force": force})
        path = Path(path)
        if path.exists() and force:
            shutil.copy2(path, path.with_name(path.name + ".bak"))
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, path)
        return path
    monkeypatch.setattr(af, "download_feat", dl)
    return src


def test_store_only_path_downloads_store(env, monkeypatch, capsys):
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,), feat=False))
    assert not env.feat.exists()
    src = _fake_store_download(env, monkeypatch)

    def boom(*a, **k):
        raise AssertionError("must not download/extract the model archive")
    monkeypatch.setattr(su, "dl_file", boom)
    monkeypatch.setattr(su, "_extract", boom)
    monkeypatch.setattr(su, "_record_url", boom)
    capsys.readouterr()
    den_apx.setup(horizons=[0])
    assert _sha(env.feat) == _sha(src)
    assert len(env.calls) == 1 and env.calls[0]["path"] == env.feat      # then updated
    assert "downloading only the store" in capsys.readouterr().out
    # complete: nothing more to do
    n = len(env.dl_calls)
    den_apx.setup(horizons=[0])
    assert len(env.dl_calls) == n and "already installed" in capsys.readouterr().out


def test_zenodo_store_preferred_over_archive_store(env, monkeypatch, capsys):
    src = _fake_store_download(env, monkeypatch)
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,), feat=True))
    assert _sha(env.feat) == _sha(src)                     # Zenodo copy, not the archive's
    assert len(env.dl_calls) == 1 and env.dl_calls[0]["force"] is False
    # force: downloaded again, the old store backed up
    env.feat.write_bytes(b"local store")
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,), name="b.tar.gz"),
                  force=True)
    assert env.dl_calls[-1]["force"] is True and _sha(env.feat) == _sha(src)
    assert env.feat.with_name("apx_feat.hdf.bak").read_bytes() == b"local store"


def test_archive_store_fallback_when_download_fails(env, capsys):
    """Backward compatibility: an archive with apx_feat.hdf, store not on Zenodo (404)."""
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,), feat=True))
    out = capsys.readouterr().out
    assert "HTTP 404" in out and "Installed the driver-feature store" in out and "from the archive" in out
    assert _sha(env.feat) == _sha(env.arch_dir / "stage_apx_model.tar.gz" / "apx_feat.hdf")
    assert len(env.dl_calls) == 1


def test_archive_store_respects_lock(env, capsys):
    env.data.mkdir(parents=True)
    lock = af._lock_path(env.feat)
    lock.write_text("other process")
    den_apx.setup(horizons=[0], archive=make_archive(env.arch_dir, horizons=(0,), feat=True))
    assert not env.feat.exists() and lock.is_file()
    assert "being written by another process" in capsys.readouterr().out
    lock.unlink()
