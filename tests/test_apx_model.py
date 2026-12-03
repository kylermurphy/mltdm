"""Tests of the den_apx prediction engine (plan section 8: 8.1, 8.7, 8.10 + validation)."""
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
