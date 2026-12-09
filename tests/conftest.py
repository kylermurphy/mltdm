"""Shared pytest configuration for mltdm.

Markers (registered in pyproject.toml [tool.pytest.ini_options]):
  network     needs internet access; skipped unless ``-m network`` is given
              or MLTDM_RUN_NETWORK=1 is set
  slow        takes more than about a minute
  needs_fx_model needs the den_fx model files (data_dir/fx_den_noAE_bz2.skops, ...);
              skipped if absent
  needs_model needs the unpacked den_apx model (``den_apx.setup()``); skipped if absent.
              Horizons checked: the marker's arguments (``needs_model(0, 48)``), else the
              test's ``h`` parameter, else all of GOLDEN_HORIZONS; a test is skipped if any
              of them has no manifest.json (partial installs skip instead of erroring).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATA = Path(__file__).parent / "data"
GOLDEN_HORIZONS = (0, 6, 24, 48)


def apx_model_available(horizons=()) -> bool:
    """VERSION.json and the manifest of each horizon in ``horizons`` exist."""
    try:
        from mltdm.den_apx.apx_model import model_dir
        mdir = model_dir()
        return (mdir / "VERSION.json").is_file() and all((mdir / f"h{int(h):02d}" / "manifest.json").is_file() for h in horizons)
    except Exception:
        return False


def _needed_horizons(item) -> tuple:
    mark = item.get_closest_marker("needs_model")
    if mark is not None and mark.args:
        return tuple(mark.args)
    params = getattr(getattr(item, "callspec", None), "params", {})
    h = params.get("h")
    if isinstance(h, (int, np.integer)) and not isinstance(h, bool):
        return (int(h),)
    return GOLDEN_HORIZONS


def network_selected(config) -> bool:
    """Network tests run only with ``-m network`` (any -m expression naming it)
    or with the environment variable MLTDM_RUN_NETWORK=1."""
    return "network" in (config.getoption("markexpr") or "") or \
        os.environ.get("MLTDM_RUN_NETWORK", "") == "1"


def fx_model_available() -> bool:
    """The den_fx noAE model file exists in data_dir (mltdm.yaml)."""
    try:
        import mltdm
        return (Path(mltdm.c_dat['data_dir']) / mltdm.c_dat['fxnoAE_m']).is_file()
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    if not network_selected(config):
        skip_net = pytest.mark.skip(
            reason="network test (run with -m network or MLTDM_RUN_NETWORK=1)")
        for it in items:
            if "network" in it.keywords:
                it.add_marker(skip_net)
    if any("needs_fx_model" in it.keywords for it in items) and not fx_model_available():
        skip_fx = pytest.mark.skip(reason="den_fx model files not installed (run den_fx.setup())")
        for it in items:
            if "needs_fx_model" in it.keywords:
                it.add_marker(skip_fx)
    avail = {}
    for it in items:
        if "needs_model" not in it.keywords:
            continue
        hs = _needed_horizons(it)
        if hs not in avail:
            avail[hs] = apx_model_available(hs)
        if not avail[hs]:
            it.add_marker(pytest.mark.skip(
                reason=f"den_apx model (horizons {list(hs)}) not installed (run den_apx.setup())"))


@pytest.fixture(scope="session")
def golden():
    """Golden REF values (dict of arrays) from tests/data/apx_golden.npz."""
    path = DATA / "apx_golden.npz"
    if not path.is_file():
        pytest.skip(f"{path} not found")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="session")
def golden_X(golden):
    """Feature DataFrames per golden horizon: ``golden_X[h]``."""
    cols = [str(c) for c in golden["feature_columns"]]
    return {h: pd.DataFrame(golden[f"X_h{h:02d}"], columns=cols) for h in GOLDEN_HORIZONS}


# --- den_fx -----------------------------------------------------------------

@pytest.fixture
def block_network(monkeypatch):
    """Any attempt to open a network connection raises (den_fx tests are offline)."""
    import socket

    def _no(*a, **k):
        raise OSError("network access blocked in this test")
    monkeypatch.setattr(socket.socket, "connect", _no)
    monkeypatch.setattr(socket, "create_connection", _no)


@pytest.fixture
def fx_data_dir(tmp_path, monkeypatch, block_network):
    """data_dir (mltdm.c_dat) pointed at tmp_path holding the synthetic
    fx_den_feat.hdf of tests/fx_synth.py; the real data_dir is never touched."""
    import mltdm
    import fx_synth
    fx_synth.write_feat_file(tmp_path)
    monkeypatch.setitem(mltdm.c_dat, "data_dir", str(tmp_path))
    return tmp_path
