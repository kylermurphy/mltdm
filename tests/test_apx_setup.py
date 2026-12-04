"""den_apx.setup() and the package's setup hint (offline, synthetic archives)."""
import hashlib
import importlib
import json
import tarfile

import numpy as np
import pandas as pd
import pytest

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

    class E:
        pass
    e = E()
    e.data, e.mdir, e.feat, e.calls, e.arch_dir = data, data / "apx_model", data / "apx_feat.hdf", \
        calls, arch_dir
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
