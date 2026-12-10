"""den_fx: random-forest thermosphere density at 400 km.

:class:`fx_den` predicts the neutral density at 400 km from FISM2 flare
bands and SYM-H (and AE, with ``dropAE=False``) on a polar magnetic local
time grid (:meth:`fx_den.pred_den_mlt`), a geographic grid
(:meth:`fx_den.pred_den_geo`) or along an orbit (:meth:`fx_den.pred_den_orb`).
The models are loaded once per session (module globals ``fx_mod`` and
``fx_noAE_mod``; :func:`clear_model_cache` frees them).
"""
import pandas as pd
import numpy as np
import os
import warnings as _warnings



# plotting
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import cartopy.crs as ccrs
from cartopy.feature.nightshade import Nightshade

# loading models
from skops.io import load as sio_load

# Types the den_fx model files hold beyond skops' default trusted types:
# skops >= 0.12 no longer trusts sklearn's tree structure by default (0.11 did).
# Only these are allowed, so another type in a file still raises.
_TRUSTED = ['sklearn.tree._tree.Tree']


from mltdm.subsol import subsol
from mltdm.config import config
from mltdm.io import dl_file
from mltdm.den_fx.fx_feat import load_feat


# variables from the configuration file: the configuration loaded when
# mltdm was imported (the same dictionary as mltdm.c_dat)
from mltdm import c_dat

# set up global variables for loading
# models so that models are only loaded
# once
fx_noAE_mod = None
fx_mod = None


def clear_model_cache():
    """Forget the loaded random-forest models (frees their memory).

    The next :class:`fx_den` object loads the model again from disk.
    Objects created before keep their model.
    """
    global fx_mod, fx_noAE_mod
    fx_mod = None
    fx_noAE_mod = None


class fx_den():
    """Random-forest density model at 400 km.

    Parameters
    ----------
    n_lat : int
        Number of latitudes of the polar grid (and half the number of
        latitudes of the geographic grid).
    n_mlt : int
        Number of magnetic local times of the polar grid (and longitudes of
        the geographic grid; n_mlt=24 gives a ~15.6 deg longitude spacing,
        -179 to 179 deg).
    input_f : str, optional
        Stored as ``self.input_f`` (not used).
    dropAE : bool
        True (default): the model without AE (inputs: four FISM2 bands and
        SYM-H). False: the model with AE.
    """

    def __init__(self, n_lat: int=30, n_mlt: int=24,
                 input_f: str=None, dropAE: bool=True):

        if dropAE:
            self.feat_cols = ['1300_02','43000_09','85550_13','94400_18',
                              'SYM_H index']

            global fx_noAE_mod
            # only load the model once
            if fx_noAE_mod is not None:
                self.rfmod = fx_noAE_mod
            else:
                fx_noAE_mod = self.load(c_dat['fxnoAE_m'])
                self.rfmod = fx_noAE_mod

            self.AE = False
        else:
            self.feat_cols = ['1300_02','43000_09','85550_13','94400_18',
                              'SYM_H index','AE']

            global fx_mod
            #only load the model once
            if fx_mod is not None:
                self.rfmod = fx_mod
            else:
                fx_mod = self.load(c_dat['fx_m'])
                self.rfmod = fx_mod

            self.AE = True


        self.input_f = input_f

        self.n_lat = n_lat
        self.n_mlt = n_mlt
        self.setup_grid()

    def load(self, mod):
        """Load model file ``mod`` from data_dir (downloaded from Zenodo if missing)."""
        file_path = os.path.join(c_dat['data_dir'],mod)

        if not os.path.exists(file_path):
            from urllib.parse import urljoin
            url_path = urljoin(c_dat['zenodo'],f'files/{mod}')

            print(f'Model file does not exist: {file_path}')
            print('Downloading model file from Zenodo to data directory')
            print(f'Downloading: {url_path}')

            dl_file(url_path,file_path)

        print(f'Loading {mod}, this will take a few minutes.')
        return sio_load(file_path, trusted=_TRUSTED)


    def setup_grid(self):
        """Set up the polar (MLT) grid and the geographic grid."""
        self.radii = np.linspace(0.999,0.001,self.n_lat) # start at 0.01 to avoid pole singularity
        self.satLat_N = np.arccos(self.radii)*180/np.pi
        self.satLat_S = -self.satLat_N

        self.mlt = np.linspace(0,24,self.n_mlt, endpoint=False) # don't include endpoint to avoid overlap
        self.theta = self.mlt*2*np.pi/24

        # setup two dimensional grid
        self.radMesh, self.thtMesh = np.meshgrid(self.radii, self.theta, indexing='ij')
        self.satlt_mesh_N, self.MLT_mesh = np.meshgrid(self.satLat_N, self.mlt, indexing='ij')
        self.satlt_mesh_S = -self.satlt_mesh_N

        # and flatten for use in appending to feature data
        self.satLat_N = self.satlt_mesh_N.flatten()
        self.satLat_S = self.satlt_mesh_S.flatten()
        self.satMLT = self.MLT_mesh.flatten()
        self.cos_theta = np.cos(self.thtMesh.flatten())
        self.sin_theta = np.sin(self.thtMesh.flatten())

        # create a grid in Geographic Coordinates
        # subsol.py is used to convert the longitude values
        # to a quasi-magnetic local time grid assuming
        # for GEO map
        self.geoLat = np.linspace(-89.,89.,self.n_lat*2) # is satLat
        self.geoLon = np.linspace(-179.,179., self.n_mlt)
        self.geoLat_msh, self.geoLon_msh = np.meshgrid(self.geoLat, self.geoLon, indexing='ij')

    @staticmethod
    def _as_frame(event):
        if isinstance(event, pd.Series):
            # need to convert to dataFrame for grid generation
            return event.to_frame().transpose().infer_objects()
        return event

    def make_grid(self, event, north: bool):
        """Repeat each feature row of ``event`` over the polar grid.

        Parameters
        ----------
        event : DataFrame or Series
            Feature rows (one row: Series).
        north : bool
            Northern (True) or southern grid.

        Returns
        -------
        DataFrame: the columns of ``event`` followed by SatLat, cos_SatMagLT
        and sin_SatMagLT; n_lat*n_mlt rows per event row (latitude-major,
        MLT fastest), RangeIndex.
        """
        evt = self._as_frame(event)
        n = len(evt)
        k = self.n_lat*self.n_mlt

        grid = evt.iloc[np.repeat(np.arange(n), k)].reset_index(drop=True)
        grid['SatLat'] = np.tile(self.satLat_N if north else self.satLat_S, n)
        grid['cos_SatMagLT'] = np.tile(self.cos_theta, n)
        grid['sin_SatMagLT'] = np.tile(self.sin_theta, n)

        return grid

    def make_geo_grid(self, event):
        """Repeat each feature row of ``event`` over the geographic grid.

        The model inputs SatLat and the magnetic local time are approximated
        by the geographic latitude and the solar local time
        (longitude - subsolar longitude)/15 + 12 h; the subsolar longitude
        of each time is in column 'sbslon'.

        Returns
        -------
        DataFrame: the columns of ``event`` followed by SatLat, cos_SatMagLT,
        sin_SatMagLT and sbslon; 2*n_lat*n_mlt rows per event row
        (latitude-major, longitude fastest), RangeIndex.
        """
        evt = self._as_frame(event)
        n = len(evt)
        k = 2*self.n_lat*self.n_mlt

        grid = evt.iloc[np.repeat(np.arange(n), k)].reset_index(drop=True)

        # GEO MLT grid requires subsolar point longitude
        times = pd.to_datetime(evt['DateTime']).to_numpy('datetime64[ns]')
        _, evt_sbslon = subsol(times)
        evt_sbslon = np.asarray(evt_sbslon, dtype=float)
        GEO_MLT = ((self.geoLon_msh.flatten()[None, :] - evt_sbslon[:, None]) / 15. + 12)%24
        GEO_MLT = GEO_MLT.ravel()

        grid["SatLat"] = np.tile(self.geoLat_msh.flatten(), n)
        grid["cos_SatMagLT"] = np.cos(GEO_MLT*2*np.pi/24.)
        grid["sin_SatMagLT"] = np.sin(GEO_MLT*2*np.pi/24.)
        grid["sbslon"] = np.repeat(evt_sbslon, k)

        return grid

    # --- feature handling shared by the prediction methods -------------

    def _feat_cached(self, s, e, prelim):
        """True if self.feat (from an earlier call) covers s..e for ``prelim``."""
        if not hasattr(self, 'feat'):
            return False
        key = getattr(self, '_feat_key', None)
        if key is None:
            # self.feat set from outside: use it if its data cover the request
            dmin = self.feat['DateTime'].min()
            dmax = self.feat['DateTime'].max()
            return not ((s < dmin) or (e > dmax))
        ks, ke, kp = key
        return (s >= ks) and (e <= ke) and (kp == prelim or kp)

    def _check_inputs(self, df, cols, what='rows'):
        """Raise on infinite model inputs, warn on missing ones."""
        X = df[cols].to_numpy(dtype=float)
        bad = np.isinf(X)
        if bad.any():
            rows = bad.any(axis=1)
            bcols = [c for c, b in zip(cols, bad.any(axis=0)) if b]
            t = list(pd.to_datetime(df.loc[rows, 'DateTime']).astype(str))
            more = f' ... ({len(t)} in all)' if len(t) > 10 else ''
            raise ValueError(
                f'{int(rows.sum())} {what} have infinite model inputs in {bcols} '
                f'(log10 of a FISM2 value of 0) at '
                f'{", ".join(t[:10])}{more}. Choose times without them.')
        nan = np.isnan(X)
        if nan.any():
            rows = nan.any(axis=1)
            ncols = [c for c, b in zip(cols, nan.any(axis=0)) if b]
            _warnings.warn(
                f'{int(rows.sum())} of {len(df)} {what} have missing (NaN) model inputs '
                f'in {ncols}; the random forest predicts them with its missing-value '
                f'handling (less reliable).', stacklevel=3)

    def _event(self, sdate, edate, prelim):
        """Feature rows for sdate..edate (edate None: the row at sdate rounded to 5 min)."""
        s = pd.to_datetime(sdate)
        if edate is None:
            s = s.round('5min')
            e = s
            ls, le = s, s
        else:
            e = pd.to_datetime(edate)
            ls, le = sdate, edate

        # check if the features have been loaded
        if not self._feat_cached(s, e, prelim):
            self.feat = load_feat(sdate=ls,edate=le,prelim=prelim)[self.feat_cols+['DateTime']]
            self._feat_key = (s, e, prelim)

        if edate is None:
            ev_id = self.feat['DateTime'] == s
        else:
            ev_id = (self.feat['DateTime'] >= s) & (self.feat['DateTime'] <= e)
        event = self.feat.loc[ev_id, self.feat_cols+['DateTime']].copy()

        if event.empty:
            what = f'at {s}' if edate is None else f'between {s} and {e}'
            raise ValueError(f'No feature data {what} (feature rows are every 5 min; '
                             f'preliminary rows hourly). Use prelim=True for recent times.')

        self._check_inputs(event, self.feat_cols, what='feature rows (times)')
        return event

    @staticmethod
    def _north(hemisphere):
        h = str(hemisphere).upper()
        if h not in ('NORTH', 'SOUTH'):
            _warnings.warn(f"Unknown hemisphere {hemisphere!r}: use 'North' or 'South'; "
                           f"using the southern hemisphere.", stacklevel=3)
        return h == 'NORTH'

    def pred_den_mlt(self, sdate: str='2003-01-01 00:00:00', edate: str=None,
                     prelim: bool=False, hemisphere: str='North'):
        """Density on the polar MLT grid.

        Parameters
        ----------
        sdate, edate : str or datetime
            Time range (inclusive). Without ``edate`` the single time
            ``sdate`` rounded to 5 min.
        prelim : bool
            Use preliminary features for times after the feature file (and
            to fill rows without SYM-H).
        hemisphere : str
            'North' or 'South' (anything else: South, with a warning).

        Returns
        -------
        DataFrame of :meth:`make_grid` with '400 km den' (kg m^-3). Also sets
        ``self.den`` (DateTime, '400 km den'), ``self.north`` and
        ``self.feat`` (features loaded, reused by later calls they cover).
        """
        event = self._event(sdate, edate, prelim)

        north = self._north(hemisphere)

        grid = self.make_grid(event,north=north)

        self.north = north

        grid['400 km den'] = self.rfmod.predict(grid.drop(columns='DateTime'))*(10**-12)

        self.den = grid[['DateTime','400 km den']]

        return grid

    def pred_den_geo(self, sdate: str='2003-01-01 00:00:00', edate: str=None,
                     prelim: bool=False):
        """Density on the geographic grid (see :meth:`make_geo_grid`).

        Geographic latitude and solar local time are used as approximations
        of the magnetic inputs of the model. Arguments as
        :meth:`pred_den_mlt`.

        Returns
        -------
        DataFrame of :meth:`make_geo_grid` with '400 km den' (kg m^-3).
        """
        event = self._event(sdate, edate, prelim)

        grid = self.make_geo_grid(event)

        grid['400 km den'] = self.rfmod.predict(grid.drop(columns=['DateTime','sbslon']))*(10**-12)

        return grid

    def pred_den_orb(self, spos: np.ndarray,
                     tol: pd.Timedelta=pd.Timedelta('2.5 minute'),
                     prelim: bool=False):
        """Density along an orbit.

        Parameters
        ----------
        spos : DataFrame
            DateTime, SatLat (magnetic latitude, deg) and SatMagLT (magnetic
            local time, h); any order, any datetime64 unit. cos_SatMagLT and
            sin_SatMagLT are added to it (in place).
        tol : Timedelta
            Largest time difference to the nearest feature row.
        prelim : bool
            Use preliminary features (see :meth:`pred_den_mlt`).

        Returns
        -------
        DataFrame: the columns of ``spos``, the features of the nearest
        feature row and '400 km den' (kg m^-3), in the order and with the
        index of ``spos``. Rows without a feature row within ``tol`` get NaN
        features (with a warning).
        """
        # spos should have datetime
        # sat lat and sat mlt to derive densities
        # the dataframe is then combined with the feature
        # dataframe to derive densities

        # load feature data (widened by tol so that the first and last
        # positions can match a feature row just outside their range)
        tmin = pd.to_datetime(spos['DateTime'].min())
        tmax = pd.to_datetime(spos['DateTime'].max())
        feat = load_feat(sdate=tmin - tol,
                         edate=tmax + tol,
                         prelim=prelim)
        feat = feat.assign(DateTime=pd.to_datetime(feat['DateTime']).astype('datetime64[ns]'))
        feat = feat.sort_values('DateTime', kind='stable')

        # add cos and sin to the position array
        spos["cos_SatMagLT"] = np.cos(spos['SatMagLT']*2*np.pi/24.)
        spos["sin_SatMagLT"] = np.sin(spos['SatMagLT']*2*np.pi/24.)

        left = spos.reset_index(drop=True)
        left = left.assign(DateTime=pd.to_datetime(left['DateTime']).astype('datetime64[ns]'),
                           _order=np.arange(len(left)))
        left = left.sort_values('DateTime', kind='stable')

        orb = pd.merge_asof(left=left,right=feat,
                            left_on='DateTime',right_on='DateTime',
                            direction='nearest',tolerance=tol)

        orb = orb.sort_values('_order', kind='stable').drop(columns='_order')
        orb.index = spos.index
        orb['DateTime'] = spos['DateTime'].to_numpy()

        pred_cols = self.feat_cols + ["SatLat","cos_SatMagLT","sin_SatMagLT"]

        self._check_inputs(orb, pred_cols, what=f'orbit positions (feature rows within {tol})')

        orb['400 km den'] = self.rfmod.predict(
            orb[pred_cols])*(10**-12)

        return orb

    # --- plots ----------------------------------------------------------

    @staticmethod
    def _select(den, date, n, name):
        """Rows of ``den`` at ``date`` (None: the first n rows) and the date."""
        if date is not None:
            date = pd.to_datetime(date)
            sel = (den['DateTime'] == date).to_numpy()
            if not sel.any():
                t = pd.to_datetime(den['DateTime'])
                rng = f'{t.min()} to {t.max()}' if len(t) else 'none'
                raise ValueError(f'{date} is not in the {name} frame (times: {rng}).')
        else:
            sel = np.zeros(len(den), dtype=bool)
            sel[0:n] = True
            date = den['DateTime'].iloc[0]
        return sel, date

    def plot_dpolar(self, den, ax=None, fig=None, date=None, theta_offset: float =-0.5*np.pi,
                    north: bool=None, **kwargs):
        """Polar plot of :meth:`pred_den_mlt` output at one time.

        Parameters
        ----------
        den : DataFrame
            :meth:`pred_den_mlt` output (or ``self.den``).
        ax, fig : optional
            Axes and figure (default: current). A non-polar axes is replaced
            by a polar one.
        date : optional
            Time to plot (default: the first time); ValueError if not in den.
        theta_offset : float
            Polar axes theta offset (default: midnight at the bottom).
        north : bool, optional
            Hemisphere. Default: from the sign of den's SatLat if present,
            else that of the last :meth:`pred_den_mlt` call.
        **kwargs
            Passed to pcolormesh.

        Returns
        -------
        The QuadMesh. A colour bar is added to ``fig``.
        """
        # check if an axis and figure are passed
        # if not grab the current ones
        if ax is None:
            # get current axis if none is passed
            ax = plt.gca()
        if fig is None:
            fig = plt.gcf()

        sel, date = self._select(den, date, self.n_lat*self.n_mlt, 'density')
        den_p = den.loc[sel, '400 km den'].to_numpy()
        if den_p.size != self.n_lat*self.n_mlt:
            raise ValueError(f'{den_p.size} density values at {date}; the polar grid has '
                             f'{self.n_lat}x{self.n_mlt} = {self.n_lat*self.n_mlt}.')

        if north is None:
            if 'SatLat' in den.columns:
                north = bool(np.nanmean(den.loc[sel, 'SatLat'].to_numpy(dtype=float)) >= 0)
            else:
                north = getattr(self, 'north', True)

        # check if the current axis is polar
        # if not change it to polar by deleting
        # it and adding another
        if ax.name != 'polar':
            rows, cols, start, _ = ax.get_subplotspec().get_geometry()
            ax.remove()
            ax = fig.add_subplot(rows, cols, start+1, projection='polar')

        im = ax.pcolormesh(self.thtMesh, self.satlt_mesh_N if north else self.satlt_mesh_S,
                           den_p.reshape(self.n_lat,self.n_mlt),
                           **kwargs)

        if north:
            ax.set_rlim(bottom=90, top=0)
        else:
            ax.set_rlim(bottom=-90, top=0)

        ax.set_theta_offset(theta_offset)
        fig.colorbar(im, ax=ax)

        return im

    def plot_dgeo(self, den, ax=None, fig=None, date=None, **kwargs):
        """Map of :meth:`pred_den_geo` output at one time on a cartopy axes.

        ``date``: time to plot (default: the first time); ValueError if not
        in den. The night side is shaded and the subsolar meridian drawn.
        ``**kwargs`` go to pcolormesh. Returns the QuadMesh; a colour bar is
        added to ``fig``.
        """
        if ax is None:
            # get current axis if none is passed
            ax = plt.gca()
        if fig is None:
            fig = plt.gcf()

        given = date is not None
        sel, date = self._select(den, date, 2*self.n_lat*self.n_mlt, 'density')
        den_p = den.loc[sel, '400 km den'].to_numpy()
        evt_sbslon = den.loc[sel, 'sbslon'].mean() if given else den['sbslon'].iloc[0]
        if den_p.size != 2*self.n_lat*self.n_mlt:
            raise ValueError(f'{den_p.size} density values at {date}; the geographic grid has '
                             f'{2*self.n_lat}x{self.n_mlt} = {2*self.n_lat*self.n_mlt}.')

        ax.coastlines()
        ax.gridlines(draw_labels=True)
        im = ax.pcolormesh(self.geoLon_msh, self.geoLat_msh,
                           den_p.reshape(self.n_lat*2, self.n_mlt),
                           **kwargs)
        ax.set_title(f"Density at: {date}", size=14)
        ax.add_feature(Nightshade(date, alpha=0.25))
        ax.axvline(evt_sbslon, ls='--',lw=2.5,color='#3fd7f3',
                   zorder=max([_.zorder for _ in ax.get_children()])+1)


        fig.colorbar(im, ax=ax)

        return im

    def plot_dorbit(self, orb, ax=None, fig=None, **kwargs):
        """Density time series of :meth:`pred_den_orb` output (log y axis).

        ``**kwargs`` go to ``ax.plot``. Returns the Line2D.
        """
        if ax is None:
            ax = plt.gca()
        if fig is None:
            fig = plt.gcf()
        if len(orb) == 0:
            raise ValueError('empty orbit frame: nothing to plot')

        line, = ax.plot(pd.DatetimeIndex(orb['DateTime']),
                        orb['400 km den'].to_numpy(dtype=float), **kwargs)
        ax.set_yscale('log')
        ax.set_ylabel('400 km density (kg m$^{-3}$)')
        ax.set_xlabel('time (UTC)')

        return line
