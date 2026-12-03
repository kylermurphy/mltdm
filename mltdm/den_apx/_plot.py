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
