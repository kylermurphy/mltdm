"""Tests of the den_apx prediction engine (plan section 8: 8.1, 8.7, 8.10 + validation)."""
import json
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import GOLDEN_HORIZONS
from mltdm.den_apx import apx_model as am

TOL = 1e-5
PHYS_ALTS = np.arange(100.0, 701.0, 2.0)


@pytest.fixture(scope="session")
def cpu_model():
    """CPU model per horizon, loaded once per session (load_horizon caches)."""
    return lambda h: am.load_horizon(h, device="cpu")


@pytest.fixture(scope="session")
def cuda_model():
    try:
        return am.load_horizon(0, device="cuda")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"CUDA not available: {e}")


def _maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    return float(np.nanmax(np.abs(a - b)))


# ── 8.1 golden ────────────────────────────────────────────────────────────────
@pytest.mark.needs_model
@pytest.mark.parametrize("h", GOLDEN_HORIZONS)
def test_golden_points_profiles(h, cpu_model, golden, golden_X):
    m = cpu_model(h)
    X = golden_X[h]
    k = f"h{h:02d}"
    assert _maxdiff(m.predict_points(X, golden["alt"]), golden[f"pts_{k}"]) < TOL
    prof = m.predict_profile(X.iloc[golden["prof_idx"]], golden["prof_alts"])
    assert _maxdiff(prof, golden[f"prof_{k}"]) < TOL


@pytest.mark.needs_model
@pytest.mark.parametrize("h", GOLDEN_HORIZONS)
def test_golden_parts(h, cpu_model, golden, golden_X):
    m = cpu_model(h)
    X = golden_X[h]
    k = f"h{h:02d}"
    p = m.parts(X, golden["alt"])
    assert _maxdiff(p["surrogate"], golden[f"sur_{k}"]) < TOL
    assert _maxdiff(p["f_O"], golden[f"fo_{k}"]) < TOL
    assert _maxdiff(p["g"], golden[f"g_{k}"]) < TOL
    assert _maxdiff(np.column_stack([p["delta_O"], p["delta_H"]]), golden[f"delta_{k}"]) < TOL
    recon = p["surrogate"] + p["delta_O"] * p["f_O"] + p["delta_H"] * p["g"]
    assert _maxdiff(recon, golden[f"pts_{k}"]) < TOL


@pytest.mark.needs_model
def test_parts_grid_reconstructs_profile(cpu_model, golden, golden_X):
    m = cpu_model(0)
    X = golden_X[0].iloc[golden["prof_idx"]]
    a = golden["prof_alts"]
    p = m.parts(X, a, grid=True)
    n, mm = len(X), len(a)
    for key in ("surrogate", "f_O", "g"):
        assert p[key].shape == (n, mm)
    assert p["delta_O"].shape == p["delta_H"].shape == (n,)
    recon = p["surrogate"] + p["delta_O"][:, None] * p["f_O"] + p["delta_H"][:, None] * p["g"]
    assert _maxdiff(recon, golden["prof_h00"]) < TOL


# ── 8.7 physics ───────────────────────────────────────────────────────────────
@pytest.mark.needs_model
@pytest.mark.parametrize("h", (0, 48))
def test_physics_profiles(h, cpu_model, golden_X):
    m = cpu_model(h)
    X = golden_X[h].iloc[:200]
    lnr = m.predict_profile(X, PHYS_ALTS)
    assert np.isfinite(lnr).all()
    d = np.diff(lnr, axis=1)
    n_bad = int((d >= 0).any(axis=1).sum())
    assert n_bad == 0, f"{n_bad} of 200 profiles not strictly decreasing (max d ln rho = {d.max():.3g})"
    h_eff = -np.diff(PHYS_ALTS) / d                       # km, finite differences
    assert (h_eff > 0).all(), f"min H_eff = {h_eff.min():.3g} km"
    fo = m.parts(X, PHYS_ALTS, grid=True)["f_O"]
    assert fo.min() >= 0.0 and fo.max() <= 1.0


# ── 8.10 device ───────────────────────────────────────────────────────────────
@pytest.mark.needs_model
def test_device_cpu(cpu_model):
    m = cpu_model(0)
    assert m.device == "cpu"
    assert all(r.model.get_params()["device"] in (None, "cpu") for r in m.regressors())


@pytest.mark.needs_model
def test_device_cuda_matches_cpu(cuda_model, cpu_model, golden, golden_X):
    assert cuda_model.device == "cuda"
    X = golden_X[0]
    m = cpu_model(0)
    assert _maxdiff(cuda_model.predict_points(X, golden["alt"]), m.predict_points(X, golden["alt"])) < TOL
    assert _maxdiff(cuda_model.predict_profile(X, golden["prof_alts"]),
                    m.predict_profile(X, golden["prof_alts"])) < TOL


@pytest.mark.needs_model
def test_device_auto(golden, golden_X):
    m = am.load_horizon(0, device="auto")
    assert m.device in ("cpu", "cuda")
    assert _maxdiff(m.predict_points(golden_X[0], golden["alt"]), golden["pts_h00"]) < TOL


@pytest.mark.needs_model
def test_device_auto_falls_back(monkeypatch, capsys):
    def broken(reg, device):
        raise RuntimeError("no such device")
    monkeypatch.setattr(am, "_CACHE", {})
    monkeypatch.setattr(am, "_AUTO_DEVICE", {})
    monkeypatch.setattr(am, "_try_device", broken)
    m = am.load_horizon(0, device="auto")
    assert m.device == "cpu"
    assert am.load_horizon(0, device="auto") is m
    out = capsys.readouterr().out
    assert out.count("CUDA not usable") == 1


@pytest.mark.needs_model
def test_device_forced_cuda_failure_raises(monkeypatch):
    def broken(reg, device):
        raise RuntimeError("no such device")
    monkeypatch.setattr(am, "_CACHE", {})
    monkeypatch.setattr(am, "_try_device", broken)
    with pytest.raises(RuntimeError, match="could not use device"):
        am.load_horizon(0, device="cuda")


@pytest.mark.needs_model
def test_device_invalid():
    with pytest.raises(ValueError, match="device"):
        am.load_horizon(0, device="tpu")


# ── validation, chunking, caching ─────────────────────────────────────────────
@pytest.mark.parametrize("h", (5, 6.5, 49, -1, "x", None))
def test_untrained_horizon(h):
    with pytest.raises(ValueError, match="horizon"):
        am.load_horizon(h)


def test_missing_model_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"den_apx\.setup\(\)"):
        am.load_horizon(0, device="cpu", model_dir=tmp_path)


@pytest.mark.needs_model
def test_cache_returns_same_object(cpu_model):
    assert am.load_horizon(0, device="cpu") is cpu_model(0)
    assert am.load_horizon(0.0, device="cpu") is cpu_model(0)


@pytest.mark.needs_model
def test_missing_column_error(cpu_model, golden_X):
    m = cpu_model(0)
    X = golden_X[0].drop(columns=["F107_tr81d"])
    with pytest.raises(KeyError, match="F107_tr81d"):
        m.predict_points(X, 400.0)
    with pytest.raises(KeyError, match="F107_tr81d"):
        m.predict_profile(X, [400.0])
    with pytest.raises(TypeError):
        m.predict_points(golden_X[0].to_numpy(), 400.0)


@pytest.mark.needs_model
def test_extra_and_reordered_columns_ignored(cpu_model, golden, golden_X):
    m = cpu_model(0)
    X = golden_X[0]
    X2 = X[X.columns[::-1]].assign(junk=1.0).astype("float64")
    assert np.array_equal(m.predict_points(X2, golden["alt"]), m.predict_points(X, golden["alt"]))


@pytest.mark.needs_model
def test_chunking_matches_unchunked(cpu_model, golden, golden_X):
    m = cpu_model(0)
    X = golden_X[0].iloc[:120]
    alt, alts = golden["alt"][:120], golden["prof_alts"]
    np.testing.assert_allclose(m.predict_points(X, alt, chunk=37), m.predict_points(X, alt, chunk=None),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(m.predict_profile(X, alts, chunk=7), m.predict_profile(X, alts, chunk=None),
                               rtol=0, atol=1e-12)
    for grid, a in ((False, alt), (True, alts)):
        p1, p2 = m.parts(X, a, grid=grid, chunk=13), m.parts(X, a, grid=grid, chunk=None)
        for k in p1:
            np.testing.assert_allclose(p1[k], p2[k], rtol=0, atol=1e-12)


@pytest.mark.needs_model
def test_scalar_altitude_and_shapes(cpu_model, golden_X):
    m = cpu_model(0)
    X = golden_X[0].iloc[:10]
    p = m.predict_points(X, 400.0)
    assert p.shape == (10,)
    np.testing.assert_allclose(p, m.predict_profile(X, [400.0])[:, 0], rtol=0, atol=1e-12)
    assert m.predict_profile(X, PHYS_ALTS).shape == (10, len(PHYS_ALTS))
    assert m.predict_points(X.iloc[:0], 400.0).shape == (0,)


# ── CPU port exactness (REF vs port) ─────────────────────────────────────────
@pytest.mark.needs_model
@pytest.mark.parametrize("h", GOLDEN_HORIZONS)
def test_golden_cpu_tight(h, cpu_model, golden, golden_X):
    """On the CPU the port reproduces REF to round-off (in practice exactly)."""
    m = cpu_model(h)
    X = golden_X[h]
    k = f"h{h:02d}"
    tight = 1e-12
    assert _maxdiff(m.predict_points(X, golden["alt"]), golden[f"pts_{k}"]) <= tight
    prof = m.predict_profile(X.iloc[golden["prof_idx"]], golden["prof_alts"])
    assert _maxdiff(prof, golden[f"prof_{k}"]) <= tight
    p = m.parts(X, golden["alt"])
    for key, g in (("surrogate", "sur"), ("f_O", "fo"), ("g", "g")):
        assert _maxdiff(p[key], golden[f"{g}_{k}"]) <= tight
    assert _maxdiff(np.column_stack([p["delta_O"], p["delta_H"]]), golden[f"delta_{k}"]) <= tight


# ── horizons and devices (no model needed) ──────────────────────────────────
@pytest.mark.parametrize("h", (6, 6.0, np.int64(6), np.int32(6), np.float64(6.0), np.array(6), "6"))
def test_horizon_scalars_accepted(h):
    assert am._check_horizon(h) == 6


@pytest.mark.parametrize("h", (np.array([6]), [6], float("inf"), float("nan"), "6.0", " 6", b"6", 6.5))
def test_horizon_bad_values(h):
    with pytest.raises(ValueError, match="horizon"):
        am._check_horizon(h)


@pytest.mark.parametrize("dev, norm", [("cpu", "cpu"), ("CPU", "cpu"), ("auto", "auto"), ("cuda", "cuda"),
                                       ("CUDA", "cuda"), ("cuda:0", "cuda"), ("gpu", "cuda"),
                                       ("gpu:0", "cuda"), ("cuda:1", "cuda:1"), ("GPU:2", "cuda:2")])
def test_norm_device(dev, norm):
    assert am._norm_device(dev) == norm


def _fake_model_dir(tmp_path, h=0, manifest=None):
    d = tmp_path / f"h{h:02d}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(manifest or {}))
    return tmp_path


@pytest.fixture
def fresh_cache(monkeypatch):
    monkeypatch.setattr(am, "_CACHE", {})
    monkeypatch.setattr(am, "_AUTO_DEVICE", {})


def test_manifest_horizon_mismatch(tmp_path):
    mdir = _fake_model_dir(tmp_path, 6, {"kind": "multimode_surrogate", "horizon_h": 0, "shapes": []})
    with pytest.raises(ValueError, match="manifest is for horizon 0"):
        am._load(mdir / "h06", 6, "ubj", "cpu")


def test_threads_load_one_object(tmp_path, monkeypatch, fresh_cache):
    mdir = _fake_model_dir(tmp_path)
    n = []

    def slow_load(hdir, h, fmt, dev):
        n.append(dev)
        time.sleep(0.2)
        return SimpleNamespace(device=dev, auto_device=False)
    monkeypatch.setattr(am, "_load", slow_load)
    out, barrier = [], threading.Barrier(3)

    def work():
        barrier.wait()
        out.append(am.load_horizon(0, device="cpu", model_dir=mdir))
    ths = [threading.Thread(target=work) for _ in range(3)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert len(n) == 1 and len({id(o) for o in out}) == 1


def test_cache_hit_needs_no_file_access(tmp_path, monkeypatch, fresh_cache):
    mdir = _fake_model_dir(tmp_path)
    monkeypatch.setattr(am, "_load", lambda hdir, h, fmt, dev: SimpleNamespace(device=dev, auto_device=False))
    m = am.load_horizon(0, device="cpu", model_dir=mdir)
    (mdir / "h00" / "manifest.json").unlink()
    assert am.load_horizon(np.int64(0), device="CPU", model_dir=mdir) is m
    am.clear_cache(h=0, device="cpu")
    with pytest.raises(FileNotFoundError):
        am.load_horizon(0, device="cpu", model_dir=mdir)


def test_clear_cache_selective(tmp_path, monkeypatch, fresh_cache):
    mdir = _fake_model_dir(_fake_model_dir(tmp_path, 0), 6)
    monkeypatch.setattr(am, "_load", lambda hdir, h, fmt, dev: SimpleNamespace(device=dev, auto_device=False))
    m0, m6 = (am.load_horizon(h, device="cpu", model_dir=mdir) for h in (0, 6))
    am.clear_cache(h=6)
    assert am.load_horizon(0, device="cpu", model_dir=mdir) is m0
    assert am.load_horizon(6, device="cpu", model_dir=mdir) is not m6
    am.clear_cache(device="cuda")
    assert am.load_horizon(0, device="cpu", model_dir=mdir) is m0
    am.clear_cache()
    assert am._CACHE == {} and am._AUTO_DEVICE == {}


def test_auto_cuda_load_failure_falls_back(tmp_path, monkeypatch, fresh_cache, capsys):
    from xgboost.core import XGBoostError
    mdir = _fake_model_dir(tmp_path)
    monkeypatch.setattr(am, "_probe_cuda", lambda hdir, fmt: None)      # the probe works ...
    calls = []

    def fake_load(hdir, h, fmt, dev):                                   # ... the full load does not
        calls.append(dev)
        if dev != "cpu":
            raise XGBoostError("cudaErrorMemoryAllocation: out of memory")
        return SimpleNamespace(device="cpu", auto_device=False)
    monkeypatch.setattr(am, "_load", fake_load)
    m = am.load_horizon(0, device="auto", model_dir=mdir)
    assert m.device == "cpu" and calls == ["cuda", "cpu"]
    assert am.load_horizon(0, device="auto", model_dir=mdir) is m and calls == ["cuda", "cpu"]
    assert capsys.readouterr().out.count("could not load horizon 0 on CUDA") == 1
    with pytest.raises(XGBoostError):                                   # forced CUDA still raises
        am.load_horizon(0, device="cuda", model_dir=mdir)


# ── predict-time fallback and warnings (fresh model objects) ─────────────────
def _fresh_h0():
    return am._load(am.model_dir() / "h00", 0, am._model_format(am.model_dir()), "cpu")


def _flaky(mod):
    """Make the first regressor fail like an out-of-memory GPU while mod.device != 'cpu'."""
    from xgboost.core import XGBoostError
    r0 = mod.coef.regressors[0]
    orig = r0.predict

    def predict(Xf):
        if mod.device != "cpu":
            raise XGBoostError("cudaErrorMemoryAllocation: out of memory")
        return orig(Xf)
    r0.predict = predict


@pytest.mark.needs_model(0)
def test_auto_predict_error_falls_back(cpu_model, golden, golden_X, capsys):
    X, alt = golden_X[0].iloc[:50], golden["alt"][:50]
    ref = cpu_model(0)
    for call in (lambda m: m.predict_points(X, alt),
                 lambda m: m.predict_profile(X, golden["prof_alts"]),
                 lambda m: m.parts(X, alt)["surrogate"]):
        mod = _fresh_h0()
        mod.device, mod.auto_device = "cuda", True      # as if created by device='auto' on CUDA
        _flaky(mod)
        got = call(mod)
        assert mod.device == "cpu"
        assert np.array_equal(got, call(ref))
        assert capsys.readouterr().out.count("CUDA prediction failed") == 1
        call(mod)
        assert "CUDA prediction failed" not in capsys.readouterr().out


@pytest.mark.needs_model(0)
def test_forced_cuda_predict_error_raises(golden_X):
    from xgboost.core import XGBoostError
    mod = _fresh_h0()
    mod.device = "cuda"                                 # forced: auto_device False
    _flaky(mod)
    with pytest.raises(XGBoostError):
        mod.predict_points(golden_X[0].iloc[:5], 400.0)


@pytest.mark.needs_model(0)
def test_warning_filter_is_narrow(golden_X):
    """On a GPU model only xgboost's mismatched-devices warning is hidden."""
    mod = _fresh_h0()
    mod.device = "cuda"                                 # activates the filter; regressors stay on CPU
    r0 = mod.coef.regressors[0]
    orig = r0.predict

    def predict(Xf):
        warnings.warn("Falling back to prediction using DMatrix due to mismatched devices.", UserWarning)
        warnings.warn("pandas: a FutureWarning from inside predict", FutureWarning)
        return orig(Xf)
    r0.predict = predict
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        mod.predict_points(golden_X[0].iloc[:5], 400.0)
    msgs = [str(w.message) for w in rec]
    assert any("FutureWarning from inside predict" in m for m in msgs)
    assert not any("mismatched devices" in m for m in msgs)


@pytest.mark.needs_model(0)
def test_cuda_aliases_share_one_object(cuda_model):
    assert am.load_horizon(0, device="cuda:0") is cuda_model
    assert am.load_horizon(0, device="CUDA") is cuda_model
    assert am.load_horizon(0, device="gpu") is cuda_model


@pytest.mark.needs_model(0)
def test_gpu_predict_is_silent(cuda_model):
    """Real GPU, fresh process: the mismatched-devices warning does not reach stderr.

    xgboost shows that warning once per process, so the load probe is stubbed
    (it would consume it silently); a control run without the filter shows it.
    """
    import subprocess
    import sys
    import mltdm
    code = ("import sys, numpy as np, pandas as pd\n"
            "from mltdm.den_apx import apx_model as am\n"
            "am._MISMATCH_MSG = sys.argv[1]\n"
            "am._try_device = lambda reg, dev: reg.set_device(dev)\n"
            "m = am.load_horizon(0, device='cuda')\n"
            "X = pd.DataFrame(np.zeros((3, len(m.columns)), np.float32), columns=m.columns)\n"
            "m.predict_points(X, 400.0)\n"
            "print('ok')\n")
    root = str(Path(mltdm.__file__).parent.parent)

    def run(pattern):
        r = subprocess.run([sys.executable, "-W", "always", "-c", code, pattern], capture_output=True,
                           text=True, cwd=root, timeout=300)
        assert r.returncode == 0 and "ok" in r.stdout, r.stderr
        return r.stderr
    assert "mismatched devices" not in run(am._MISMATCH_MSG)
    assert "mismatched devices" in run("no-such-warning")            # control: detectable
