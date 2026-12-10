"""den_fx fx_den: predictions, feature cache, input checks and plots (stand-in model)."""
import importlib
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skops")
pytest.importorskip("EUVpy")
pytest.importorskip("cartopy")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import fx_synth as fs  # noqa: E402

pytestmark = pytest.mark.usefixtures("fx_data_dir")


@pytest.fixture
def mod():
    return importlib.import_module("mltdm.den_fx.fx_den")


@pytest.fixture
def m(mod):
    return fs.make_standin(mod.fx_den)


@pytest.fixture
def count_loads(mod, monkeypatch):
    calls = []
    real = mod.load_feat

    def wrapped(**kw):
        calls.append(kw)
        return real(**kw)
    monkeypatch.setattr(mod, "load_feat", wrapped)
    return calls


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


QUIET = '2005-08-23 06:00:00'     # rows without NaN/zero


# --- F1/F2: single time (edate=None) ---------------------------------------------

def test_pred_den_mlt_single_time(m):
    g = m.pred_den_mlt(sdate='2005-08-23 06:02:00')       # rounded to 06:00
    assert len(g) == m.n_lat * m.n_mlt
    assert (g['DateTime'] == pd.Timestamp(QUIET)).all()
    r = m.pred_den_mlt(sdate=QUIET, edate=QUIET)
    np.testing.assert_array_equal(g['400 km den'], r['400 km den'])


def test_pred_den_geo_single_time(m):
    g = m.pred_den_geo(sdate=QUIET)
    assert len(g) == 2 * m.n_lat * m.n_mlt
    assert g['sbslon'].nunique() == 1


def test_single_time_after_cached_range(m, count_loads):
    m.pred_den_mlt(sdate='2005-08-23 00:00', edate='2005-08-23 12:00')
    g = m.pred_den_mlt(sdate=QUIET)
    assert len(count_loads) == 1
    assert (g['DateTime'] == pd.Timestamp(QUIET)).all()


def test_no_data_raises_clear_error(m, mod, monkeypatch):
    monkeypatch.setattr(mod, "load_feat", lambda **k: fs.make_feat_frame().iloc[:0].drop(columns='index'))
    with pytest.raises(ValueError, match="No feature data"):
        m.pred_den_mlt(sdate='1999-01-01 00:00')


# --- F11: feature cache ------------------------------------------------------------

def test_feature_cache(m, count_loads):
    m.pred_den_mlt(sdate='2005-08-23 00:00', edate='2005-08-23 12:00')
    m.pred_den_geo(sdate='2005-08-23 01:00', edate='2005-08-23 02:00')   # inside: reused
    assert len(count_loads) == 1
    m.pred_den_mlt(sdate='2005-08-23 01:00', edate='2005-08-23 02:00', prelim=True)  # prelim differs
    assert len(count_loads) == 2
    m.pred_den_mlt(sdate='2005-08-23 01:00', edate='2005-08-23 02:00')  # cache was prelim: reused
    assert len(count_loads) == 2
    m.pred_den_mlt(sdate='2005-08-23 00:00', edate='2005-08-23 03:00')  # outside the cached request
    assert len(count_loads) == 3
    assert count_loads[-1] == {'sdate': '2005-08-23 00:00', 'edate': '2005-08-23 03:00', 'prelim': False}


# --- F5 / F6: input checks ---------------------------------------------------------

def test_zero_fism_raises_clear_error(m):
    with pytest.raises(ValueError) as e:
        m.pred_den_mlt(sdate='2005-08-25 05:00', edate='2005-08-25 07:00')
    msg = str(e.value)
    assert "1 feature rows" in msg and fs.ZERO_FISM_COL in msg and "2005-08-25 06:00:00" in msg
    assert m.rfmod.calls == []
    with pytest.raises(ValueError, match="infinite"):
        m.pred_den_geo(sdate='2005-08-25 06:00')


def test_zero_fism_orbit_raises(m):
    # 06:01 matches the 06:00 row just before the requested range
    sp = pd.DataFrame({'DateTime': pd.to_datetime(['2005-08-25 06:01']), 'SatLat': [1.], 'SatMagLT': [2.]})
    with pytest.raises(ValueError, match="infinite"):
        m.pred_den_orb(sp)


def test_nan_inputs_warn(m):
    with pytest.warns(UserWarning, match=r"1 of 3 feature rows .*SYM_H index"):
        m.pred_den_mlt(sdate='2005-08-24 12:05', edate='2005-08-24 12:15')
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.pred_den_mlt(sdate=QUIET, edate='2005-08-23 07:00')


def test_orbit_out_of_tolerance_warns(m):
    sp = pd.DataFrame({'DateTime': [pd.Timestamp('2005-08-23 06:00'), pd.Timestamp('2005-08-25 23:59:59')],
                       'SatLat': [10., 20.], 'SatMagLT': [3., 4.]})
    with pytest.warns(UserWarning, match="orbit positions"):
        o = m.pred_den_orb(sp, tol=pd.Timedelta('1 minute'))
    assert np.isnan(o['400 km den'].iloc[1]) and np.isfinite(o['400 km den'].iloc[0])


def test_unknown_hemisphere_warns_and_is_south(m):
    with pytest.warns(UserWarning, match="Unknown hemisphere"):
        g = m.pred_den_mlt(sdate=QUIET, hemisphere='S')
    assert m.north is False and (g['SatLat'] < 0).all()


# --- plots -------------------------------------------------------------------------

def test_plot_dpolar_south_uses_southern_mesh(m):
    g = m.pred_den_mlt(sdate=QUIET, hemisphere='South')
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='polar')
    im = m.plot_dpolar(g, ax=ax, fig=fig)
    c = np.asarray(im.get_coordinates())[..., 1]      # cell edges (extrapolated by 'nearest')
    assert c.max() < 5 and c.min() < -85 and c.mean() < 0
    assert len(fig.axes) == 2                         # colour bar added
    lo, hi = ax.get_ylim()
    assert lo == -90 and hi == 0


def test_plot_dpolar_hemisphere_from_frame_and_kwarg(m):
    gN = m.pred_den_mlt(sdate=QUIET, hemisphere='North')
    gS = m.pred_den_mlt(sdate=QUIET, hemisphere='South')    # self.north is now False
    fig, axs = plt.subplots(1, 3, subplot_kw={'projection': 'polar'})
    imN = m.plot_dpolar(gN, ax=axs[0], fig=fig)               # from SatLat sign
    assert np.asarray(imN.get_coordinates())[..., 1].mean() > 0
    imS = m.plot_dpolar(m.den, ax=axs[1], fig=fig)            # no SatLat: self.north
    assert np.asarray(imS.get_coordinates())[..., 1].mean() < 0
    imK = m.plot_dpolar(gS, ax=axs[2], fig=fig, north=True)   # explicit
    assert np.asarray(imK.get_coordinates())[..., 1].mean() > 0
    assert len(fig.axes) == 6
    del gS


def test_plot_dpolar_replaces_non_polar_axes_and_date(m):
    g = m.pred_den_mlt(sdate='2005-08-23 06:00', edate='2005-08-23 06:10')
    fig, ax = plt.subplots()
    im = m.plot_dpolar(g, ax=ax, fig=fig, date='2005-08-23 06:05', cmap='plasma')
    assert im.axes.name == 'polar'
    sel = g['DateTime'] == pd.Timestamp('2005-08-23 06:05')
    np.testing.assert_array_equal(np.asarray(im.get_array()).ravel(), g.loc[sel, '400 km den'].to_numpy())


def test_plot_date_not_in_frame(m):
    g = m.pred_den_mlt(sdate=QUIET)
    with pytest.raises(ValueError, match="is not in the density frame"):
        m.plot_dpolar(g, date='2001-01-01 00:00')
    geo = m.pred_den_geo(sdate=QUIET)
    import cartopy.crs as ccrs
    fig = plt.figure()
    ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
    with pytest.raises(ValueError, match="is not in the density frame"):
        m.plot_dgeo(geo, ax=ax, fig=fig, date='2001-01-01 00:00')


def test_plot_dgeo_and_notebook_layout(m):
    """The RF_predict overview layout: two colour bars removed with fig.delaxes."""
    import cartopy.crs as ccrs
    from matplotlib.gridspec import GridSpec
    date = '2005-08-23 06:05:00'
    denMLT = m.pred_den_mlt(sdate='2005-08-23 06:00', edate='2005-08-23 06:10')
    denGeo = m.pred_den_geo(sdate='2005-08-23 06:00', edate='2005-08-23 06:10')
    fig = plt.figure(figsize=(10, 4))
    gs = GridSpec(1, 2, width_ratios=[1, 2])
    ax1 = fig.add_subplot(gs[0], projection='polar')
    ax2 = fig.add_subplot(gs[1], projection=ccrs.PlateCarree())
    m.plot_dpolar(denMLT, ax=ax1, date=date, vmin=0, vmax=1)
    geo_im = m.plot_dgeo(denGeo, ax=ax2, date=date, vmin=0, vmax=1)
    assert len(fig.axes) == 4
    fig.delaxes(fig.axes[2])
    fig.delaxes(fig.axes[2])
    fig.colorbar(geo_im, ax=ax2, orientation='horizontal', label='Neutral Density')
    assert len(fig.axes) == 3
    assert ax2.get_title() == f'Density at: {pd.Timestamp(date)}'


def test_plot_dorbit(m):
    sp = pd.DataFrame({'DateTime': pd.date_range('2005-08-23 06:00', periods=20, freq='1min'),
                       'SatLat': np.linspace(-60, 60, 20), 'SatMagLT': np.linspace(0, 23, 20)})
    o = m.pred_den_orb(sp)
    fig, ax = plt.subplots()
    line = m.plot_dorbit(o, ax=ax, lw=0.5, label='fx')
    assert ax.get_yscale() == 'log'
    assert line.get_label() == 'fx'
    np.testing.assert_array_equal(line.get_ydata(), o['400 km den'].to_numpy())
    with pytest.raises(ValueError):
        m.plot_dorbit(o.iloc[:0], ax=ax)


# --- F22: model cache and loading ----------------------------------------------------

class _Truthless:
    """A model object whose truth value is False (or raises), like some estimators."""
    def __bool__(self):
        raise TypeError("ambiguous")


def test_model_cache_is_not_none(mod, monkeypatch):
    loads = []
    monkeypatch.setattr(mod.fx_den, "load", lambda self, f: loads.append(f) or _Truthless())
    monkeypatch.setattr(mod, "fx_noAE_mod", None)
    monkeypatch.setattr(mod, "fx_mod", None)
    a = mod.fx_den(dropAE=True)
    b = mod.fx_den(dropAE=True)
    assert a.rfmod is b.rfmod and len(loads) == 1
    c = mod.fx_den(dropAE=False)
    assert c.AE and len(loads) == 2
    mod.clear_model_cache()
    assert mod.fx_mod is None and mod.fx_noAE_mod is None
    mod.fx_den(dropAE=True)
    assert len(loads) == 3


def test_load_downloads_missing_model(mod, monkeypatch, fx_data_dir, capsys):
    got = {}
    monkeypatch.setattr(mod, "dl_file", lambda url, f: got.update(url=url, f=f) or open(f, 'wb').close())
    monkeypatch.setattr(mod, "sio_load", lambda f, trusted=None: ('model', str(f)))
    m = object.__new__(mod.fx_den)
    out = m.load('x.skops')
    assert out == ('model', str(fx_data_dir / 'x.skops'))
    assert got['url'].endswith('files/x.skops')
    printed = capsys.readouterr().out
    assert f"Model file does not exist: {fx_data_dir / 'x.skops'}" in printed
    assert "Downloading: " + got['url'] in printed


def test_package_namespace():
    import mltdm
    import mltdm.den_fx as den_fx
    for n in ['load_feat', 'subsol', 'config', 'dl_file', 'c_dat', 'fx_mod', 'fx_noAE_mod',
              'ccrs', 'Nightshade', 'sio_load', 'pd', 'np', 'plt', 'fx_den', 'setup',
              'clear_model_cache']:
        assert hasattr(den_fx, n), n
    assert den_fx.c_dat is mltdm.c_dat
