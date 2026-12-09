# -*- coding: utf-8 -*-
"""Plotting helpers for :class:`mltdm.den_apx.apx_den.apx_den`.

matplotlib is imported lazily (inside the functions), so importing den_apx
does not import matplotlib; cartopy is imported only by ``apx_den.plot_dgeo``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOG_LABEL = "log10 ρ [kg m⁻³]"
LIN_LABEL = "ρ [kg m⁻³]"


def axes_fig(ax=None, fig=None):
    """``ax`` or ``plt.gca()``; ``fig`` or the figure of ``ax``."""
    import matplotlib.pyplot as plt
    if ax is None:
        ax = plt.gca() if fig is None else fig.gca()
    if fig is None:
        fig = ax.figure
    return ax, fig


def replace_axes(ax, fig, **subplot_kw):
    """Remove ``ax`` and add a new axes at the same position (e.g. ``projection='polar'``)."""
    spec = ax.get_subplotspec()
    pos = ax.get_position()
    ax.remove()
    if spec is not None:
        return fig.add_subplot(spec, **subplot_kw)
    return fig.add_axes(pos, **subplot_kw)


def select_time(df: pd.DataFrame, date=None):
    """Rows of one time: ``date`` (any datetime-like) or the first DateTime. Returns (rows, Timestamp)."""
    if len(df) == 0:
        raise ValueError("empty DataFrame: nothing to plot")
    t = pd.DatetimeIndex(df["DateTime"])
    if date is None:
        d = t[0]
    else:
        d = pd.Timestamp(date)
        if d.tzinfo is not None:
            d = d.tz_convert("UTC").tz_localize(None)
    sel = np.asarray(t == d)
    if not sel.any():
        u = t.unique()
        raise ValueError(f"no rows at {d}; the DataFrame holds {len(u)} time(s) "
                         f"{u.min()} .. {u.max()}")
    return df.loc[sel], d


def grid_values(rows: pd.DataFrame, shape, log=True, what="map"):
    """Density of one time reshaped to ``shape`` (log10 if ``log``)."""
    n = int(np.prod(shape))
    if len(rows) != n:
        raise ValueError(f"{what}: {len(rows)} rows for one time, expected {n} for grid {shape}; "
                         f"was the DataFrame made by this apx_den object (same grid)?")
    v = rows["den"].to_numpy(float).reshape(shape)
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.log10(v)
    return v


def check_grid(rows: pd.DataFrame, checks, what="map"):
    """After the row-count check: the coordinates of ``rows`` must be the grid's.

    ``checks``: (column, expected array of the grid shape, label) triples;
    columns missing from ``rows`` are skipped. Catches frames from another
    grid with the same number of points, and sorted or filtered frames.
    """
    for col, exp, lab in checks:
        if col not in rows:
            continue
        v = rows[col].to_numpy(float).reshape(np.shape(exp))
        if not np.allclose(v, exp, rtol=0, atol=1e-6, equal_nan=False):
            raise ValueError(f"{what}: the {lab} of the rows do not match this apx_den grid "
                             f"(shape {np.shape(exp)}); pass the unsorted output of the matching "
                             f"pred_* method of an apx_den object with the same grid")


def slice_shape(rows: pd.DataFrame, what="plot_altlat"):
    """(lats, alts) of one time of pred_den_altlat output (latitude-major, then altitude).

    The altitude period is where the first altitude recurs (robust to repeated
    latitudes); the layout is then checked.
    """
    lat = rows["lat"].to_numpy(float)
    alt = rows["alt"].to_numpy(float)
    rec = np.flatnonzero(alt[1:] == alt[0])
    m = int(rec[0]) + 1 if len(rec) else len(alt)
    if len(alt) % m:
        raise ValueError(f"{what}: {len(alt)} rows are not a latitude x altitude slice "
                         f"(altitude period {m}); pass the unsorted output of pred_den_altlat")
    A = alt.reshape(-1, m)
    L = lat.reshape(-1, m)
    if not (np.all(A == A[0]) and np.all(L == L[:, :1])):
        raise ValueError(f"{what}: rows are not ordered latitude-major then altitude; pass the "
                         f"unsorted output of pred_den_altlat")
    return L[:, 0], A[0]


def span_edges(t: pd.DatetimeIndex, a: int, b: int):
    """Time span covering samples a..b (inclusive): from the midpoint with the previous
    sample to the midpoint with the next; at the ends +- half the median spacing."""
    n = len(t)
    half = (pd.Series(t).diff().dropna().median() / 2) if n > 1 else pd.Timedelta(seconds=30)
    if pd.isna(half):
        half = pd.Timedelta(seconds=30)
    lo = t[a] - ((t[a] - t[a - 1]) / 2 if a > 0 else half)
    hi = t[b] + ((t[b + 1] - t[b]) / 2 if b < n - 1 else half)
    return lo, hi


def cbar_label(log):
    return LOG_LABEL if log else LIN_LABEL


def horizon_txt(rows: pd.DataFrame) -> str:
    h = np.unique(rows["horizon_h"].to_numpy())
    return f"h={h[0]} h" if len(h) == 1 else f"h={h.min()}-{h.max()} h"


def prelim_txt(rows: pd.DataFrame) -> str:
    return " [prelim]" if "prelim" in rows and rows["prelim"].to_numpy(bool).any() else ""


def date_txt(d) -> str:
    d = pd.Timestamp(d)
    return f"{d:%Y-%m-%d %H:%M}" if d.second == 0 and d.microsecond == 0 else f"{d}"


def runs(mask):
    """(start, stop) index pairs of the True runs of a boolean array (stop inclusive)."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    starts = np.flatnonzero(d == 1)
    stops = np.flatnonzero(d == -1) - 1
    return list(zip(starts, stops))
