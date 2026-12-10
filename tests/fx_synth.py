"""Synthetic data and a stand-in model for the den_fx tests.

Used by tests/conftest.py (fixtures) and tests/data/fx_golden/make_fx_golden.py
(golden snapshots). Nothing here imports mltdm.den_fx, so importing this module
works in environments without skops/EUVpy.
"""
from pathlib import Path

import numpy as np
import pandas as pd

GOLDEN_DIR = Path(__file__).parent / "data" / "fx_golden"

FISM_COLS = ['1300_02', '43000_09', '85550_13', '94400_18']
FEAT_COLS_NOAE = FISM_COLS + ['SYM_H index']
FEAT_COLS_AE = FEAT_COLS_NOAE + ['AE']
FILE_COLS = ['index', 'DateTime'] + FISM_COLS + ['SYM_H index', 'AE']

# synthetic feature file: 3 days of 5-min rows
SYN_START = '2005-08-23 00:00:00'
SYN_END = '2005-08-25 23:55:00'
ZERO_FISM_TIME = pd.Timestamp('2005-08-25 06:00:00')   # '85550_13' == 0 here
ZERO_FISM_COL = '85550_13'
NAN_SYMH_TIME = pd.Timestamp('2005-08-24 12:10:00')    # 'SYM_H index' is NaN here

# windows used by the golden snapshots (inside the file, away from the zero)
WIN_S = '2005-08-24 12:00:00'
WIN_E = '2005-08-24 12:30:00'


def make_feat_frame():
    """Synthetic fx_den_feat table (same columns and dtypes as the real file)."""
    t = pd.date_range(SYN_START, SYN_END, freq='5min')
    n = len(t)
    rng = np.random.default_rng(20051)
    ph = np.arange(n) / 288. * 2 * np.pi
    df = pd.DataFrame({
        'index': np.arange(n, dtype='float64'),
        'DateTime': t.astype('datetime64[ns]'),
        '1300_02': 2.9e7 * (1 + 0.2 * np.sin(ph)) * (1 + 0.01 * rng.standard_normal(n)),
        '43000_09': 8.0e9 * (1 + 0.05 * np.sin(ph + 1)) * (1 + 0.005 * rng.standard_normal(n)),
        '85550_13': 2.9e9 * (1 + 0.03 * np.cos(ph)) * (1 + 0.005 * rng.standard_normal(n)),
        '94400_18': 1.7e9 * (1 + 0.03 * np.sin(ph + 2)) * (1 + 0.005 * rng.standard_normal(n)),
        'SYM_H index': np.round(-60 - 80 * np.sin(ph / 3.) + 5 * rng.standard_normal(n)),
        'AE': np.round(600 + 300 * np.abs(np.sin(ph * 2)) + 20 * rng.standard_normal(n)),
    })
    # appended rows of the real file carry no 'index'
    df.loc[df['DateTime'] >= '2005-08-25 12:00', 'index'] = np.nan
    df.loc[df['DateTime'] == ZERO_FISM_TIME, ZERO_FISM_COL] = 0.0
    df.loc[df['DateTime'] == NAN_SYMH_TIME, ['SYM_H index', 'AE']] = np.nan
    return df[FILE_COLS]


def write_feat_file(folder, df=None):
    """Write the synthetic table as ``folder/fx_den_feat.hdf`` (as create_feat does)."""
    df = make_feat_frame() if df is None else df
    path = Path(folder) / 'fx_den_feat.hdf'
    df.to_hdf(path, key='fx_den_feat', complevel=2, format='table',
              data_columns=['DateTime'])
    return path


class StandInModel:
    """Deterministic replacement for the random forest.

    predict = 3 + sum_i w_i x_i with distinct weights, so the order of the
    columns matters; NaN propagates; infinite input raises like sklearn.
    Every call's input columns and dtypes are recorded in ``calls``.
    """

    def __init__(self):
        self.calls = []

    def predict(self, X):
        self.calls.append({'columns': list(X.columns),
                           'dtypes': [str(d) for d in X.dtypes],
                           'n': len(X)})
        a = X.to_numpy(dtype=float)
        if np.isinf(a).any():
            raise ValueError("Input X contains infinity or a value too large for dtype('float64').")
        w = 0.1 * (np.arange(a.shape[1]) + 1) * np.array([1., -1.] * a.shape[1])[:a.shape[1]]
        return 3. + a @ w

    @property
    def last_columns(self):
        return self.calls[-1]['columns']


def make_standin(fx_den, dropAE=True, n_lat=30, n_mlt=24):
    """An fx_den object with the stand-in model, without loading the real model."""
    m = object.__new__(fx_den)
    m.feat_cols = list(FEAT_COLS_NOAE if dropAE else FEAT_COLS_AE)
    m.AE = not dropAE
    m.rfmod = StandInModel()
    m.input_f = None
    m.n_lat = n_lat
    m.n_mlt = n_mlt
    m.setup_grid()
    return m


def orbit_positions():
    """20 sorted satellite positions inside the golden window."""
    rng = np.random.default_rng(7)
    sec = np.sort(rng.integers(0, 3600, 20))
    return pd.DataFrame({
        'DateTime': pd.Timestamp(WIN_S) + pd.to_timedelta(sec, unit='s'),
        'SatLat': np.round(rng.uniform(-85, 85, 20), 3),
        'SatMagLT': np.round(rng.uniform(0, 24, 20), 3),
        'alt': 400.,
    })


# real feature rows (from fx_den_feat.hdf, FISM not yet log10) for the
# real-model golden test, with a satellite position per row
REAL_ROWS = pd.DataFrame({
    'DateTime': pd.to_datetime(['2003-10-29 18:00', '2004-11-08 06:00', '2005-08-24 12:00',
                                '2008-06-15 00:00', '2012-03-09 03:00', '2015-03-17 20:00',
                                '2017-09-08 01:00', '2019-07-01 12:00', '2021-11-04 10:00',
                                '2024-05-10 22:00']),
    '1300_02': [1.324162e+08, 4.354225e+07, 2.883945e+07, 4.035231e+06, 5.201329e+07,
                4.262029e+07, 3.737157e+07, 5.525054e+06, 2.072496e+07, 1.219216e+08],
    '43000_09': [1.255056e+10, 8.777347e+09, 7.976600e+09, 5.754096e+09, 9.064544e+09,
                 9.132088e+09, 7.326656e+09, 5.760690e+09, 8.311336e+09, 1.278093e+10],
    '85550_13': [3.692516e+09, 3.033390e+09, 2.871777e+09, 2.453947e+09, 3.059360e+09,
                 3.067800e+09, 2.762506e+09, 2.453788e+09, 2.855418e+09, 3.556774e+09],
    '94400_18': [2.174738e+09, 1.745899e+09, 1.684236e+09, 1.447269e+09, 1.816769e+09,
                 1.820454e+09, 1.676532e+09, 1.492426e+09, 1.704165e+09, 2.151872e+09],
    'SYM_H index': [-156., -387., -154., -25., -38., -160., -142., -13., -89., -280.],
    'AE': [1484., 1105., 1031., 300., 1025., 1033., 882., 203., 885., 803.],
    'SatLat': [65., -70., 0., 30., -45., 80., 10., -20., 55., 45.],
    'SatMagLT': [0., 3., 6., 9., 12., 15., 18., 21., 1.5, 22.5],
})


def real_model_X(feat_cols=FEAT_COLS_NOAE):
    """Model input of REAL_ROWS in the column order fx_den uses."""
    X = REAL_ROWS[list(feat_cols)].copy()
    for c in FISM_COLS:
        X[c] = np.log10(X[c])
    X['SatLat'] = REAL_ROWS['SatLat']
    X['cos_SatMagLT'] = np.cos(REAL_ROWS['SatMagLT'] * 2 * np.pi / 24.)
    X['sin_SatMagLT'] = np.sin(REAL_ROWS['SatMagLT'] * 2 * np.pi / 24.)
    return X


# --- frame <-> npz helpers for golden snapshots ---------------------------

def frame_to_npz_dict(df, prefix):
    """Columns of ``df`` as plain arrays (datetimes as int64 ns) plus metadata."""
    out = {f'{prefix}__columns': np.array(list(df.columns), dtype=str),
           f'{prefix}__dtypes': np.array([str(d) for d in df.dtypes], dtype=str),
           f'{prefix}__index': np.asarray(df.index, dtype='int64')}
    for i, c in enumerate(df.columns):
        s = df[c]
        if c == 'DateTime':
            out[f'{prefix}__c{i}'] = pd.to_datetime(s).to_numpy('datetime64[ns]').astype('int64')
        else:
            out[f'{prefix}__c{i}'] = s.to_numpy(dtype='float64')
    return out


def assert_frame_matches_golden(df, golden, prefix, check_index=True, rtol=1e-13):
    """Same columns (and order), shape and values as the snapshot; dtypes not compared.

    DateTime and the index must match exactly. Float values may differ by
    ``rtol`` (see :func:`assert_close`): the default 1e-13 allows the few-ulp differences of
    other numpy/pandas versions; the real random forest sums its trees in
    parallel, so its tests pass a larger value. ``rtol=0`` requires exact values.
    """
    cols = [str(c) for c in golden[f'{prefix}__columns']]
    assert list(df.columns) == cols, (list(df.columns), cols)
    n = len(golden[f'{prefix}__c0'])
    assert df.shape == (n, len(cols))
    if check_index:
        np.testing.assert_array_equal(np.asarray(df.index, dtype='int64'), golden[f'{prefix}__index'])
    for i, c in enumerate(cols):
        exp = golden[f'{prefix}__c{i}']
        if c == 'DateTime':
            got = pd.to_datetime(df[c]).to_numpy('datetime64[ns]').astype('int64')
            np.testing.assert_array_equal(got, exp, err_msg=c)
        else:
            got = df[c].to_numpy(dtype='float64')
            assert_close(got, exp, rtol=rtol, err_msg=c)


def assert_close(got, exp, rtol=1e-13, err_msg=''):
    """Equal to ``rtol`` of the largest |value| of ``exp`` (NaN where NaN);
    scaled so values near zero, where sums cancel, are not over-tested.
    ``rtol=0``: exactly equal."""
    got, exp = np.asarray(got, dtype='float64'), np.asarray(exp, dtype='float64')
    if not rtol:
        np.testing.assert_array_equal(got, exp, err_msg=err_msg)
        return
    scale = np.nanmax(np.abs(exp)) if np.isfinite(exp).any() else 0.
    np.testing.assert_allclose(got, exp, rtol=rtol, atol=rtol * scale, err_msg=err_msg)


def golden_rows(golden, prefix, rows):
    """Snapshot ``prefix`` restricted to the positional ``rows``."""
    out = {k: v for k, v in golden.items() if k.startswith(prefix + '__')}
    for k in list(out):
        last = k.split('__')[-1]
        if last == 'index' or (last[0] == 'c' and last[1:].isdigit()):
            out[k] = out[k][rows]
    return out


# Orbit snapshots: the first position (12:00:18) found no feature row before
# the refactor (the 12:00 row was outside the loaded range [12:00:18, ...],
# so its features and density were NaN). pred_den_orb now loads the range
# widened by ``tol``; that row now matches the 12:00 feature row. All other
# rows are unchanged.
ORB_CHANGED_ROWS = [0]
