"""den_fx smoke test: setup() then a prediction, as in the README, with the downloads mocked.

The served model files are small random forests saved with skops, so the real loading code
(including the list of trusted types) runs; the feature file is the synthetic one.
"""
import importlib
import shutil

import numpy as np
import pytest

pytest.importorskip("skops")
pytest.importorskip("EUVpy")
pytest.importorskip("cartopy")

import fx_synth as fs  # noqa: E402


@pytest.fixture
def served(tmp_path):
    """Folder with the three files of the Zenodo record."""
    from skops.io import dump
    from sklearn.ensemble import RandomForestRegressor

    d = tmp_path / "zenodo"
    d.mkdir()
    fs.write_feat_file(d)
    rng = np.random.default_rng(1)
    for name, cols in [("fx_den_noAE_bz2.skops", fs.FEAT_COLS_NOAE), ("fx_den_bz2.skops", fs.FEAT_COLS_AE)]:
        X = fs.real_model_X(cols)
        dump(RandomForestRegressor(n_estimators=3, random_state=0).fit(X, rng.uniform(1, 10, len(X))), d / name)
    return d


@pytest.mark.parametrize("dropAE", [True, False])
def test_setup_then_predict(served, tmp_path, monkeypatch, block_network, dropAE):
    import mltdm
    import mltdm.den_fx as den_fx
    mod = importlib.import_module("mltdm.den_fx.fx_den")
    st = importlib.import_module("mltdm.den_fx.setup")

    data_dir = tmp_path / "data"
    monkeypatch.setitem(mltdm.c_dat, "data_dir", str(data_dir))
    monkeypatch.setattr(st, "dl_file", lambda url, f: shutil.copy(served / url.rsplit("/", 1)[-1], f))
    # don't reuse a model loaded by another test, or leave this one behind
    monkeypatch.setattr(mod, "fx_mod", None)
    monkeypatch.setattr(mod, "fx_noAE_mod", None)

    den_fx.setup()
    assert sorted(p.name for p in data_dir.iterdir()) == sorted(p.name for p in served.iterdir())

    m = den_fx.fx_den(n_lat=5, n_mlt=8, dropAE=dropAE)
    out = m.pred_den_mlt(sdate="2005-08-23 06:00:00")
    assert len(out) == 5 * 8
    # the forests were fitted to 1..10 (in 1e-12 kg m^-3)
    assert out["400 km den"].between(1e-12, 1e-11).all()
