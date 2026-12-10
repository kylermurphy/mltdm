# -*- coding: utf-8 -*-
"""Feature data of the den_fx random-forest model.

The features (FISM2 flare bands 1300_02, 43000_09, 85550_13, 94400_18 and
OMNI SYM-H and AE, 5-min cadence) are kept in ``data_dir/fx_den_feat.hdf``
(key 'fx_den_feat'). :func:`load_feat` reads them (log10 of the FISM2 bands)
and extends the file with new data when needed (:func:`append_feat`).
Preliminary features for times not yet in the file come from
:func:`load_prelim_feat` (OMNI / Kyoto real-time Dst and NEUVAC FISM2
estimates from F10.7).

The file is always written atomically (temporary file + replace), so an
interrupted update never leaves a partial file.
"""
import os
import socket

from urllib.parse import urljoin
from dateutil.relativedelta import relativedelta


import pandas as pd
import numpy as np

from EUVpy.tools import processIndices
from EUVpy.tools import spectralAnalysis
from EUVpy.NEUVAC import neuvac


import mltdm
from mltdm import io

# Default timeout (s) for socket operations that do not set their own.
# Kept for compatibility: third-party downloads (EUVpy's F10.7) rely on it.
# mltdm's own downloads (mltdm.io) pass explicit timeouts.
socket.setdefaulttimeout(30)

FEAT_FILE = 'fx_den_feat.hdf'
FEAT_KEY = 'fx_den_feat'
_LOG_COLS = ['1300_02', '43000_09', '85550_13', '94400_18']
_FISM_COLS = ['1300_02', '43000_09', '85550_13', '94400_18', 'DateTime']
_OMNI_COLS = ['SYM_H index', 'AE', 'DateTime']
_TOL = pd.Timedelta('2.5 minute')
_HDF_KW = dict(complevel=2, format='table', data_columns=['DateTime'])


def _feat_file():
    return os.path.join(mltdm.c_dat['data_dir'], FEAT_FILE)


def _write_feat(feat_dat, path=None):
    """Atomic write of the feature table (same layout as before)."""
    io.write_hdf_atomic(feat_dat, path or _feat_file(), key=FEAT_KEY, **_HDF_KW)


def _ns(df):
    """``df`` with its DateTime column as datetime64[ns] (pandas 3 parses
    times at other resolutions, and merge_asof needs equal ones)."""
    return df.assign(DateTime=pd.to_datetime(df['DateTime']).astype('datetime64[ns]'))


def _merge_fism_omni(fism, omni):
    fism, omni = _ns(fism), _ns(omni)
    omni = omni.set_index('DateTime')
    fism = fism.set_index('DateTime')
    feat = pd.merge_asof(left=fism, right=omni,
                         right_index=True, left_index=True,
                         direction='nearest', tolerance=_TOL)
    return feat.reset_index()


def create_feat():
    """Build ``data_dir/fx_den_feat.hdf`` from the FISM2 flare_bands.nc file
    and OMNI 5-min data (2003 to 2022-01-01). Large downloads; takes long."""
    #create feature dataset that we can load

    # use the flare.nc file to create an initial
    # feature dataset
    fism, _ = io.fism_flare(rcols=_FISM_COLS)

    # the netcdf file has large gaps after 2022-01-01
    # hard code edate so only continous data is loaded
    sdate = fism['DateTime'].min()+pd.offsets.YearBegin(-1)
    edate = pd.to_datetime('2022-01-01')

    omni = io.omni(sdate=sdate,edate=edate, rcols=_OMNI_COLS)
    omni = omni[(omni['DateTime'] >= fism['DateTime'].min()) &
                (omni['DateTime'] < edate)]

    feat_dat = _merge_fism_omni(fism, omni)

    _write_feat(feat_dat)


def append_feat(edate: str=None):
    """Extend the feature file with FISM2 daily files and OMNI 5-min data up to ``edate``.

    New rows are downloaded from the day of the last row with a valid
    'SYM_H index' to ``edate`` (default: now, UTC). Only rows up to the last
    new row with a valid 'SYM_H index' are appended (OMNI lags FISM2; the
    rest is added by a later update). Stored rows after the last valid SYM_H
    (an old NaN tail) are replaced by the new rows for the same times; all
    earlier rows are never changed. The file is written atomically and only
    if something changed.

    Returns
    -------
    The whole feature table (not log10), the stored one if nothing could be
    added.
    """
    feat_f = _feat_file()
    feat_dat = pd.read_hdf(feat_f)

    if edate is None:
        edate = pd.Timestamp.now(tz='UTC').tz_localize(None)

    valid = feat_dat['SYM_H index'].notna()
    last_ok = feat_dat.loc[valid, 'DateTime'].max() if valid.any() else feat_dat['DateTime'].max()
    sdate = f'{last_ok.year:04}-{last_ok.month:02}-{last_ok.day:02}'

    if pd.to_datetime(edate) < pd.to_datetime(sdate):
        return feat_dat

    # read in the new data
    try:
        fism = io.fism_flare_day(sdate=sdate,edate=edate, rcols=_FISM_COLS)
        if fism.empty:
            print(f'No new FISM2 data between {sdate} and {edate}; feature file not updated.')
            return feat_dat
        omni = io.omni(sdate=sdate,edate=edate, rcols=_OMNI_COLS)
    except Exception as e:
        # no data to append
        print(f'Could not download new feature data ({type(e).__name__}: {e}); '
              f'using the stored features (up to {feat_dat["DateTime"].max()}).')
        return feat_dat

    omni = omni[(omni['DateTime'] >= fism['DateTime'].min()) &
                (omni['DateTime'] <= fism['DateTime'].max())]

    # merge the omni and FISM data
    feat_app = _merge_fism_omni(fism, omni)

    # only up to the last valid SYM-H value
    ok = feat_app['SYM_H index'].notna()
    if not ok.any():
        print(f'No new OMNI SYM-H data after {last_ok}; feature file not updated.')
        return feat_dat
    feat_app = feat_app[feat_app['DateTime'] <= feat_app.loc[ok, 'DateTime'].max()]

    # stored rows after the last valid SYM-H are replaced by new rows
    repl = (feat_dat['DateTime'] > last_ok) & feat_dat['DateTime'].isin(feat_app['DateTime'])
    keep = feat_dat[~repl]

    # append the new data to original data
    feat_new = pd.concat([keep,feat_app],ignore_index=True)
    feat_new = feat_new.drop_duplicates(subset='DateTime')
    feat_new = feat_new.sort_values('DateTime', kind='stable').reset_index(drop=True)

    if len(feat_new) == len(feat_dat) and not repl.any():
        return feat_dat

    _write_feat(feat_new)

    return feat_new


def _get_feat_file(feat_f):
    """Download the feature file from Zenodo; build it if that fails."""
    try:
        z_url = urljoin(mltdm.c_dat['zenodo'],'files/')
        f_url = urljoin(z_url,'fx_den_feat.hdf')
        print(f'Feature file {feat_f} not found; downloading {f_url}')
        io.dl_file(f_url,feat_f)
    except Exception as e:
        print(f'Could not download the feature file ({type(e).__name__}: {e}).')
        print('Building it from the FISM2 flare bands and OMNI 5-min data instead '
              '(large downloads; this takes a long time).')
        create_feat()


def _empty_geomag():
    return pd.DataFrame({'DateTime': pd.Series(dtype='datetime64[ns]'),
                         'SYM_H index': pd.Series(dtype='float64'),
                         'AE': pd.Series(dtype='float64')})


def _fill_symh(feat_dat, geomag):
    """Fill NaN 'SYM_H index' (and AE) of ``feat_dat`` rows from ``geomag``.

    First the nearest geomag row within 2.5 min (5-min OMNI; also AE), then,
    for rows still missing, the latest geomag value within the hour before
    (hourly Kyoto Dst is labelled with the start of its hour).
    """
    g = geomag.dropna(subset=['SYM_H index']).sort_values('DateTime')
    miss = feat_dat['SYM_H index'].isna().to_numpy()
    if g.empty or not miss.any():
        return feat_dat
    g = g.assign(DateTime=g['DateTime'].astype('datetime64[ns]'))
    feat_dat = feat_dat.copy()
    tgt = pd.DataFrame({'DateTime': feat_dat['DateTime'].to_numpy()[miss].astype('datetime64[ns]'),
                        '_row': np.flatnonzero(miss)}).sort_values('DateTime')
    near = pd.merge_asof(tgt, g[['DateTime', 'SYM_H index', 'AE']], on='DateTime',
                         direction='nearest', tolerance=_TOL)
    back = pd.merge_asof(tgt, g[['DateTime', 'SYM_H index']], on='DateTime',
                         direction='backward', tolerance=pd.Timedelta('59min'))
    symh = near['SYM_H index'].fillna(back['SYM_H index']).to_numpy()
    rows = near['_row'].to_numpy()
    jc = feat_dat.columns.get_loc('SYM_H index')
    feat_dat.iloc[rows, jc] = symh
    if 'AE' in feat_dat.columns:
        ja = feat_dat.columns.get_loc('AE')
        ae_old = feat_dat['AE'].to_numpy()[rows]
        feat_dat.iloc[rows, ja] = np.where(np.isnan(ae_old), near['AE'].to_numpy(), ae_old)
    n = int(np.isfinite(symh).sum())
    if n:
        print(f'Filled {n} of {len(rows)} feature rows without SYM-H with preliminary values.')
    return feat_dat


def _add_prelim(feat_dat, sdate, edate):
    """load_feat(prelim=True): fill rows without SYM-H, add preliminary rows after the file."""
    edt = pd.to_datetime(edate)

    # rows in range without SYM-H (F4ii)
    if not feat_dat.empty and feat_dat['SYM_H index'].isna().any():
        nan_t = feat_dat.loc[feat_dat['SYM_H index'].isna(), 'DateTime']
        try:
            geomag = _prelim_geomag(nan_t.min() - _TOL, nan_t.max() + _TOL)
        except Exception as e:
            print(f'Could not load preliminary SYM-H ({type(e).__name__}: {e}).')
            geomag = _empty_geomag()
        feat_dat = _fill_symh(feat_dat, geomag)

    # load preliminary data
    if feat_dat.empty:
        p_dt = np.inf
    else:
        p_dt = (edt-feat_dat['DateTime'].max()).total_seconds()
    if p_dt > 3600:
        if feat_dat.empty:
            psdate = sdate if sdate is not None else edt - pd.Timedelta('1D')
        else:
            psdate = feat_dat['DateTime'].max()

        prelim_feat = load_prelim_feat(sdate=psdate, edate=edate)

        # archive rows win over preliminary rows at the same time
        feat_dat = pd.concat([feat_dat,prelim_feat], ignore_index=True)
        feat_dat = feat_dat.drop_duplicates(subset='DateTime', keep='first').reset_index(drop=True)

    return feat_dat


def load_feat(sdate: str=None, edate: str=None, prelim: bool=False, update: bool=True):
    """Load the den_fx features (log10 of the FISM2 bands).

    Parameters
    ----------
    sdate, edate : str or datetime, optional
        Both given: rows with sdate <= DateTime <= edate. Only ``sdate``: the
        single row at sdate rounded to 5 min (no update, no preliminary
        data). Only ``edate``: rows up to edate. Neither: the whole file (no
        update, no preliminary data).
    prelim : bool, optional
        With ``edate``: fill rows without SYM-H and add rows after the end
        of the file from preliminary data (:func:`load_prelim_feat`;
        archive rows win at the same time).
    update : bool, optional
        If True (default) and ``edate`` is more than a day after the last
        row read (or nothing was read), the file is first extended with
        :func:`append_feat` (downloads). False never changes the file.

    Returns
    -------
    Pandas dataframe with DateTime, the four log10 FISM2 bands,
    'SYM_H index' and AE. A FISM2 value of 0 gives -inf.
    """
    feat_f = _feat_file()

    # if the feature data doesn't exist
    # download it
    # if it can't be downloaded create it
    if not os.path.exists(feat_f):
        _get_feat_file(feat_f)

    # setup where statements to only read in data that we need
    if sdate is not None and edate is not None:
        where = f'(DateTime>="{sdate}") & (DateTime<="{edate}")'
    elif sdate is not None:
        srnd = pd.to_datetime(sdate).round('5min')
        where = f'DateTime=="{srnd}"'
    elif edate is not None:
        where = f'DateTime<="{edate}"'
    else:
        where = None

    feat_dat = pd.read_hdf(feat_f, where=where)

    if edate is not None:
        edt = pd.to_datetime(edate)
        if not feat_dat.empty:
            dt = (edt-feat_dat['DateTime'].max()).total_seconds()
        else:
            dt = -1

        if update and (feat_dat.empty or dt > 86399):
            feat_dat = append_feat(edate=edate)
            gd = feat_dat['DateTime']<=edt
            if sdate is not None:
                gd &= feat_dat['DateTime']>=pd.to_datetime(sdate)
            feat_dat = feat_dat[gd].reset_index(drop=True)

        # load preliminary data
        if prelim:
            feat_dat = _add_prelim(feat_dat, sdate, edate)

    # log the columns for predictions
    with np.errstate(divide='ignore', invalid='ignore'):
        for i in _LOG_COLS:
            feat_dat[i] = np.log10(feat_dat[i])

    if 'index' in feat_dat.columns:
        feat_dat = feat_dat.drop(columns='index')

    return feat_dat


def repair_feat(sdate: str=None, edate: str=None, path: str=None, dry_run: bool=False):
    """Fill stored rows whose 'SYM_H index' is NaN from OMNI 5-min data.

    For the rows of the feature file (``path``, default
    data_dir/fx_den_feat.hdf) between ``sdate`` and ``edate`` (default: all)
    with a NaN 'SYM_H index', OMNI 5-min data of the affected years are
    downloaded and SYM-H and AE (where NaN) are taken from the nearest OMNI
    row within 2.5 min, as when the file was built. Nothing else changes.
    The file is written atomically, and only if a value was filled.

    This rewrites the operational feature file: keep a copy of the file
    before running it, or test it on a copy first (``path=``, ``dry_run=True``).

    Returns
    -------
    dict with 'nan_rows' (rows without SYM-H in range), 'filled' (rows that
    got a value) and 'written' (bool).
    """
    path = path or _feat_file()
    feat_dat = pd.read_hdf(path)
    sel = feat_dat['SYM_H index'].isna()
    if sdate is not None:
        sel &= feat_dat['DateTime'] >= pd.to_datetime(sdate)
    if edate is not None:
        sel &= feat_dat['DateTime'] <= pd.to_datetime(edate)
    res = {'nan_rows': int(sel.sum()), 'filled': 0, 'written': False}
    if not sel.any():
        return res

    t = feat_dat.loc[sel, 'DateTime']
    omni = io.omni(sdate=t.min(), edate=t.max(), rcols=_OMNI_COLS)
    omni = omni.dropna(subset=['SYM_H index']).sort_values('DateTime')
    tgt = pd.DataFrame({'DateTime': t.to_numpy().astype('datetime64[ns]'),
                        '_row': np.flatnonzero(sel.to_numpy())}).sort_values('DateTime')
    near = pd.merge_asof(tgt, omni.assign(DateTime=omni['DateTime'].astype('datetime64[ns]')),
                         on='DateTime', direction='nearest', tolerance=_TOL)
    ok = near['SYM_H index'].notna().to_numpy()
    res['filled'] = int(ok.sum())
    if dry_run or not ok.any():
        return res

    rows = near['_row'].to_numpy()[ok]
    feat_dat.iloc[rows, feat_dat.columns.get_loc('SYM_H index')] = near['SYM_H index'].to_numpy()[ok]
    ae_old = feat_dat['AE'].to_numpy()[rows]
    feat_dat.iloc[rows, feat_dat.columns.get_loc('AE')] = np.where(
        np.isnan(ae_old), near['AE'].to_numpy()[ok], ae_old)
    _write_feat(feat_dat, path)
    res['written'] = True
    return res


def _prelim_geomag(sdate, edate):
    """SYM-H (and AE) for load_prelim_feat: OMNI 5-min, then Kyoto real-time Dst.

    OMNI rows with SYM-H are used first; if they end more than an hour
    before ``edate`` the rest comes from Kyoto real-time Dst (hourly, AE NaN)
    via :func:`mltdm.io.kyoto_dst_rt` (months the server no longer keeps are
    skipped; blank, fill and future hours are dropped).
    """
    # load omni data first
    # drop rows where Sym-H is NaN (this is the variable typically used)
    try:
        omni_data = io.omni(sdate=sdate, edate=edate)[_OMNI_COLS].dropna(subset=['SYM_H index'])

        gd_omni = (omni_data['DateTime'] >= sdate) & (omni_data['DateTime'] <= edate)
        omni_data = omni_data[gd_omni]
    except Exception as e:
        print(f'No OMNI 5-min data for {sdate} to {edate} ({type(e).__name__}: {e}); '
              'using Kyoto real-time Dst.')
        omni_data = _empty_geomag()

    # check what data we are missing
    # if we are missing more than 1 hour
    # data fill it with data from Kyoto (which is more complete but less accurate)
    ke = pd.to_datetime(edate)
    if omni_data.empty or (ke-omni_data['DateTime'].max()).total_seconds() > 3600.:
        if omni_data.empty:
            ks = pd.to_datetime(sdate)
        else:
            ks = omni_data['DateTime'].max()
        try:
            ky = io.kyoto_dst_rt(ks, ke)
        except Exception as e:
            print(f'Could not load Kyoto real-time Dst ({type(e).__name__}: {e}).')
            ky = pd.DataFrame({'DateTime': pd.Series(dtype='datetime64[ns]'),
                               'Dst': pd.Series(dtype='float64')})
        ky = ky[(ky['DateTime'] > ks) & (ky['DateTime'] <= ke)].dropna(subset=['Dst'])
        ky_df = pd.DataFrame({'DateTime': ky['DateTime'].to_numpy(),
                              'SYM_H index': ky['Dst'].astype(float).to_numpy(),
                              'AE': np.nan})
        omni_data = pd.concat([omni_data, ky_df], ignore_index=True)

    return omni_data


def load_prelim_feat(sdate: str=None, edate: str=None):
    """Preliminary features for sdate to edate.

    SYM-H from OMNI 5-min data, completed with Kyoto real-time Dst (hourly;
    AE NaN) when OMNI ends more than an hour before ``edate``. The FISM2
    bands are NEUVAC estimates from daily F10.7 (CelesTrak, else LISIRD),
    matched backward within 36 h. Not log10.
    """
    omni_data = _prelim_geomag(sdate, edate)

    # load modeled fism data from neuvac
    neu_sdate = pd.to_datetime(sdate)-relativedelta(days=1)
    neu_edate = pd.to_datetime(edate)+relativedelta(days=1)

    try:
        print('Loading F10.7 from CelesTrak for the NEUVAC FISM2 estimates')
        f107times, f107, _, f107b = processIndices.getCelestTrackInd(
                                        dateStart=neu_sdate.strftime("%Y-%m-%d"),
                                        dateEnd=neu_edate.strftime("%Y-%m-%d"))
    except Exception as e:
        print(f'CelesTrak F10.7 not available ({type(e).__name__}: {e}); using LISIRD F10.7')
        f107times, f107, _, f107b = processIndices.getCLSF107(neu_sdate.strftime("%Y-%m-%d"),
                                                          neu_edate.strftime("%Y-%m-%d"),
                                                          truncate=False, rewrite=True)


    # get neuvac Soloman bands
    neuvacIrrSolomon, _, _, _ = neuvac.neuvacEUV(f107, f107b, bands='SOLOMON')

    fism_neuvac = pd.DataFrame( )
    fism_neuvac['DateTime'] = pd.to_datetime(f107times)
    fism_neuvac['1300_02'] = spectralAnalysis.spectralFlux(neuvacIrrSolomon[:,2],13.)/100.**2
    fism_neuvac['43000_09'] = spectralAnalysis.spectralFlux(neuvacIrrSolomon[:,9],430.)/100.**2
    fism_neuvac['85550_13'] = spectralAnalysis.spectralFlux(neuvacIrrSolomon[:,13],855.5)/100.**2
    fism_neuvac['94400_18'] = spectralAnalysis.spectralFlux(neuvacIrrSolomon[:,18],944.)/100.**2

    # days whose NEUVAC estimate is not positive (an implausible, e.g. partial,
    # F10.7 of the current day gives 0) are dropped: their times use the
    # previous day (within the 36 h tolerance) instead of log10(0) = -inf
    bad = ~(fism_neuvac[_LOG_COLS] > 0).all(axis=1)
    if bad.any():
        print(f'Ignoring NEUVAC FISM2 estimates of {bad.sum()} day(s) with non-positive '
              f'values (F10.7 {list(np.asarray(f107)[bad.to_numpy()])}): '
              f'{list(fism_neuvac.loc[bad, "DateTime"].astype(str))}')
        fism_neuvac = fism_neuvac[~bad]

    # merge the arrays
    feat_df = pd.merge_asof(_ns(omni_data).sort_values('DateTime'),
                            _ns(fism_neuvac).sort_values('DateTime'),
                            on='DateTime', direction='backward',
                            tolerance=pd.Timedelta('36 hours'))

    return feat_df
