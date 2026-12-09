"""den_apx plot methods (plan 8.9): smoke tests on small grids, Agg backend.

Uses the real driver store read-only (``update=False``), no driver downloads.

Coastlines: cartopy downloads the Natural Earth coastline the first time a map
with coastlines is drawn. The ``coast`` fixture tries to fetch it once (fast
if cached); if that fails (offline), ``GeoAxes.coastlines`` is replaced by a
no-op for the test, so the plots still run and draw, and only the assertion
that a coastline feature was added is skipped.
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.collections import QuadMesh  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import importlib  # noqa: E402

# the module (mltdm.den_apx.apx_den is the class, as den_fx.fx_den)
ad = importlib.import_module("mltdm.den_apx.apx_den")

pytestmark = pytest.mark.needs_model

T = pd.Timestamp("2024-05-10 22:00")        # Gannon storm, archive drivers in the store


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def m():
    return ad.apx_den(n_lat=4, n_lon=6, n_lt=6, alts=np.arange(100, 701, 100.0),
                      device="cpu", update=False)


@pytest.fixture(scope="module")
def _coast_ok():
    pytest.importorskip("cartopy")
    from cartopy.io import shapereader
    try:
        shapereader.natural_earth(resolution="110m", category="physical", name="coastline")
        return True
    except Exception:                    # offline / download refused
        return False


@pytest.fixture
def coast(_coast_ok, monkeypatch):
    """True if real coastlines can be drawn; else coastlines() is a no-op for this test."""
    if not _coast_ok:
        from cartopy.mpl.geoaxes import GeoAxes
        monkeypatch.setattr(GeoAxes, "coastlines", lambda self, *a, **k: None)
    return _coast_ok


def _draw(fig):
    fig.canvas.draw()                    # render everything (catches draw-time errors)


def test_plot_dgeo_converts_axes(m, coast):
    from cartopy.mpl.geoaxes import GeoAxes
    from cartopy.mpl.feature_artist import FeatureArtist
    g = m.pred_den_geo(T, T + pd.Timedelta(hours=1), alt=400)
    fig, ax = plt.subplots(2, 1)
    im = m.plot_dgeo(g, ax=ax[1], fig=fig)
    assert isinstance(im, QuadMesh)
    gax = im.axes
    assert isinstance(gax, GeoAxes)
    assert gax.get_position().y1 < ax[0].get_position().y0     # took the lower slot
    assert ax[1] not in fig.axes and ax[0] in fig.axes
    assert "400 km" in gax.get_title() and "h=0 h" in gax.get_title()
    assert "2024-05-10 22:00" in gax.get_title()
    feats = [c for c in gax.get_children() if isinstance(c, FeatureArtist)]
    assert len(feats) >= (2 if coast else 1)          # (coastlines +) Nightshade
    z = np.log10(g["den"].to_numpy()[:m.geoLat_msh.size])
    np.testing.assert_allclose(im.get_array().ravel(), z)
    _draw(fig)
    # date selection, log=False, a given GeoAxes is used as it is
    fig2 = plt.figure()
    im2 = m.plot_dgeo(g, date="2024-05-10 23:00", log=False, cmap="plasma")
    assert "23:00" in im2.axes.get_title()
    np.testing.assert_allclose(im2.get_array().ravel(), g["den"].to_numpy()[m.geoLat_msh.size:])
    assert im2.get_cmap().name == "plasma"
    im3 = m.plot_dgeo(g, ax=im2.axes, fig=fig2)
    assert im3.axes is im2.axes
    with pytest.raises(ValueError, match="no rows"):
        m.plot_dgeo(g, ax=im2.axes, date="2024-05-11")


def test_plot_dpolar(m):
    p = m.pred_den_lt(T, alt=400, hemisphere="North")
    fig, ax = plt.subplots()
    im = m.plot_dpolar(p, ax=ax)
    assert isinstance(im, QuadMesh) and im.axes.name == "polar" and ax not in fig.axes
    pax = im.axes
    assert pax.get_theta_offset() == pytest.approx(-0.5 * np.pi)
    assert [t.get_text() for t in pax.get_xticklabels()] == ["00", "06", "12", "18"]
    lo, hi = pax.get_ylim()
    assert (lo, hi) == (90, 0)                     # pole at the centre
    assert "North" in pax.get_title()
    _draw(fig)
    # LT 12 sector is at the top: theta 12h = pi, plus offset -pi/2 -> pi/2 (up)
    assert (np.pi + pax.get_theta_offset()) == pytest.approx(0.5 * np.pi)
    # South, log=False, already-polar axes kept
    s = m.pred_den_lt(T, alt=400, hemisphere="South")
    fig2 = plt.figure()
    pax2 = fig2.add_subplot(projection="polar")
    im2 = m.plot_dpolar(s, ax=pax2, fig=fig2, log=False)
    assert im2.axes is pax2 and pax2.get_ylim() == (-90, 0) and "South" in pax2.get_title()
    np.testing.assert_allclose(im2.get_array().ravel(), s["den"].to_numpy())
    _draw(fig2)


def test_plot_dpolar_date_and_grid_check(m):
    p = m.pred_den_lt(T, T + pd.Timedelta(hours=2), alt=300, freq="1h")
    plt.figure()
    im = m.plot_dpolar(p, date=T + pd.Timedelta(hours=2))
    assert "2024-05-11 00:00" in im.axes.get_title()
    n = m.satLT.size
    np.testing.assert_allclose(im.get_array().ravel(), np.log10(p["den"].to_numpy()[2 * n:]))
    other = ad.apx_den(n_lat=3, n_lon=4, n_lt=4, update=False)
    with pytest.raises(ValueError, match="same grid"):
        other.plot_dpolar(p)


def test_plot_profile(m):
    pr = m.pred_den_profile(T, [60, 0, -60], [0, 90, -120])
    fig = plt.figure()
    axd, axh = m.plot_profile(pr)
    assert isinstance(axd, plt.Axes) and isinstance(axh, plt.Axes)
    assert axd.get_xscale() == "log"
    assert len(axd.get_lines()) == 3 and len(axh.get_lines()) == 3
    assert axd.get_legend() is not None
    # same altitude axis
    assert axh.get_ylim() == axd.get_ylim()
    np.testing.assert_allclose(axh.get_lines()[0].get_xdata(), pr["H_eff"].to_numpy()[:len(m.alts)])
    _draw(fig)
    # single profile, no H_eff panel
    plt.figure()
    axd, axh = m.plot_profile(m.pred_den_profile(T, 10, 20), show_heff=False, color="k")
    assert axh is None and len(axd.get_lines()) == 1 and axd.get_legend() is None
    assert axd.get_lines()[0].get_color() == "k"


def test_plot_altlat(m):
    sl = m.pred_den_altlat([T, T + pd.Timedelta(hours=1)], lt=14)
    fig = plt.figure()
    im = m.plot_altlat(sl)
    assert isinstance(im, QuadMesh)
    assert "LT 14.0 h" in im.axes.get_title() and "22:00" in im.axes.get_title()
    nl, na = len(m.geoLat), len(m.alts)
    z = np.log10(sl["den"].to_numpy()[:nl * na]).reshape(nl, na).T
    np.testing.assert_allclose(im.get_array().reshape(z.shape), z)
    _draw(fig)
    plt.figure()
    im2 = m.plot_altlat(m.pred_den_altlat(T, lon=30.0), log=False, date=T, contours=False)
    assert "lon 30.0" in im2.axes.get_title()
    _draw(im2.figure)


def test_plot_dorbit(m):
    t = pd.date_range(T - pd.Timedelta(hours=3), T, freq="10min")
    spos = pd.DataFrame({"DateTime": t, "lat": np.linspace(-80, 80, len(t)),
                         "lon": np.linspace(-170, 170, len(t)), "alt": 400.0})
    orb = m.pred_den_orb(spos)
    orb["obs"] = orb["den"] * 1.1
    fig, ax = plt.subplots()
    line = m.plot_dorbit(orb, ax=ax, obs_col="obs", color="C3")
    assert isinstance(line, Line2D) and line.axes is ax
    assert ax.get_yscale() == "log" and len(ax.get_lines()) == 2
    np.testing.assert_allclose(line.get_ydata(), orb["den"].to_numpy())
    assert ax.get_legend() is not None
    _draw(fig)
    # prelim rows are shaded
    orb2 = orb.assign(prelim=np.arange(len(orb)) >= len(orb) - 5)
    fig2, ax2 = plt.subplots()
    m.plot_dorbit(orb2, ax=ax2)
    assert len(ax2.patches) == 1 and "prelim" in ax2.get_title()
    with pytest.raises(KeyError):
        m.plot_dorbit(orb, ax=ax2, obs_col="nope")


def test_plot_runs_helper():
    from mltdm.den_apx import _plot
    assert _plot.runs([0, 1, 1, 0, 1]) == [(1, 2), (4, 4)]
    assert _plot.runs([0, 0]) == []


# ── review batch C: labels, colourbars, grid checks, prelim spans ────────────────
def test_plot_dgeo_right_labels_off_and_colorbar_kwarg(m, coast):
    g = m.pred_den_geo(T, alt=400)
    fig = plt.figure()
    im = m.plot_dgeo(g)
    gax = im.axes
    from cartopy.mpl.gridliner import Gridliner
    gls = [a for a in gax.artists if isinstance(a, Gridliner)] or getattr(gax, "_gridliners", [])
    assert len(gls) == 1 and gls[0].right_labels is False and gls[0].left_labels
    n_axes = len(fig.axes)
    assert n_axes == 2                                  # map + colourbar
    m.plot_dgeo(g, ax=gax, colorbar=False)              # redraw on the same axes
    assert len(fig.axes) == n_axes
    _draw(fig)


def test_plot_colorbar_false_polar_altlat(m):
    p = m.pred_den_lt(T, alt=400)
    fig = plt.figure()
    im = m.plot_dpolar(p, colorbar=False)
    assert len(fig.axes) == 1 and im.axes in fig.axes
    m.plot_dpolar(p, ax=im.axes)                        # default: adds one
    assert len(fig.axes) == 2
    fig2 = plt.figure()
    im2 = m.plot_altlat(m.pred_den_altlat(T, lt=12.0), colorbar=False)
    assert fig2.axes == [im2.axes]


def test_plot_grid_mismatch_same_row_count_raises(m):
    pytest.importorskip("cartopy")
    other = ad.apx_den(n_lat=6, n_lon=4, n_lt=4, alts=m.alts, device="cpu", update=False)
    g = m.pred_den_geo(T, alt=400)
    assert other.geoLat_msh.size == len(g)              # 12 x 4 == 8 x 6
    with pytest.raises(ValueError, match="latitudes.*do not match"):
        other.plot_dgeo(g)
    p = m.pred_den_lt(T, alt=400)
    assert other.satLT.size == len(p)                   # 6 x 4 == 4 x 6
    with pytest.raises(ValueError, match="do not match"):
        other.plot_dpolar(p)
    # sorted / reordered frames of the right grid
    with pytest.raises(ValueError, match="do not match"):
        m.plot_dgeo(g.sort_values("den"))
    with pytest.raises(ValueError, match="do not match"):
        m.plot_dpolar(p.sort_values("den"))
    sl = m.pred_den_altlat(T, lt=14.0)
    with pytest.raises(ValueError, match="pred_den_altlat"):
        m.plot_altlat(sl.sort_values("den"))


def test_plot_altlat_repeated_latitudes(m):
    sl = m.pred_den_altlat(T, lt=14.0, lats=[0.0, 0.0, 30.0])
    plt.figure()
    im = m.plot_altlat(sl, contours=False)
    na = len(m.alts)
    np.testing.assert_allclose(im.get_array().reshape(na, 3),
                               np.log10(sl["den"].to_numpy()).reshape(3, na).T)


def _span_x(patch):
    import matplotlib.dates as mdates
    if hasattr(patch, "get_width"):
        x0, x1 = patch.get_x(), patch.get_x() + patch.get_width()
    else:
        xs = patch.get_xy()[:, 0]
        x0, x1 = xs.min(), xs.max()
    return mdates.num2date(x0).replace(tzinfo=None), mdates.num2date(x1).replace(tzinfo=None)


def test_plot_dorbit_single_prelim_sample_has_width(m):
    t = pd.date_range(T - pd.Timedelta(hours=1), T, freq="10min")
    spos = pd.DataFrame({"DateTime": t, "lat": 10.0, "lon": 20.0, "alt": 400.0})
    orb = m.pred_den_orb(spos)
    fig, ax = plt.subplots()
    m.plot_dorbit(orb.assign(prelim=np.arange(len(orb)) == 3), ax=ax)
    assert len(ax.patches) == 1
    x0, x1 = _span_x(ax.patches[0])
    assert abs(pd.Timestamp(x0) - (t[3] - pd.Timedelta("5min"))) < pd.Timedelta("1s")
    assert abs(pd.Timestamp(x1) - (t[3] + pd.Timedelta("5min"))) < pd.Timedelta("1s")
    # a run at the end extends half a spacing past the last sample
    fig2, ax2 = plt.subplots()
    m.plot_dorbit(orb.assign(prelim=np.arange(len(orb)) >= len(orb) - 2), ax=ax2)
    x0, x1 = _span_x(ax2.patches[0])
    assert abs(pd.Timestamp(x1) - (t[-1] + pd.Timedelta("5min"))) < pd.Timedelta("1s")
    assert abs(pd.Timestamp(x0) - (t[-2] - pd.Timedelta("5min"))) < pd.Timedelta("1s")
