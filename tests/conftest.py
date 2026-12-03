"""Shared pytest configuration for mltdm.

Markers (registered here, not in pyproject.toml):
  network     needs internet access; skipped unless ``-m network`` is given
              or MLTDM_RUN_NETWORK=1 is set
  slow        takes more than about a minute
  needs_model needs the unpacked den_apx model (``den_apx.setup()``); skipped if absent
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATA = Path(__file__).parent / "data"
GOLDEN_HORIZONS = (0, 6, 24, 48)


def pytest_configure(config):
    config.addinivalue_line("markers", "network: needs internet access")
    config.addinivalue_line("markers", "slow: takes more than about a minute")
    config.addinivalue_line("markers", "needs_model: needs the unpacked den_apx model files")


def apx_model_available() -> bool:
    try:
        from mltdm.den_apx.apx_model import model_dir
        return (model_dir() / "VERSION.json").is_file()
    except Exception:
        return False


def network_selected(config) -> bool:
    """Network tests run only with ``-m network`` (any -m expression naming it)
    or with the environment variable MLTDM_RUN_NETWORK=1."""
    return "network" in (config.getoption("markexpr") or "") or \
        os.environ.get("MLTDM_RUN_NETWORK", "") == "1"


def pytest_collection_modifyitems(config, items):
    if not network_selected(config):
        skip_net = pytest.mark.skip(
            reason="network test (run with -m network or MLTDM_RUN_NETWORK=1)")
        for it in items:
            if "network" in it.keywords:
                it.add_marker(skip_net)
    if any("needs_model" in it.keywords for it in items) and not apx_model_available():
        skip = pytest.mark.skip(reason="den_apx model not installed (run den_apx.setup())")
        for it in items:
            if "needs_model" in it.keywords:
                it.add_marker(skip)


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
