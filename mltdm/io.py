# -*- coding: utf-8 -*-

import os
import requests
import pathlib
import functools
import shutil
from io import StringIO

#from tqdm.auto import tqdm
from tqdm import tqdm

from urllib.request import urlopen
from urllib.parse import urljoin
from urllib.request import urlretrieve
import urllib.error

import pandas as pd
import numpy as np
import netCDF4 as nc

from scipy.io import readsav




import mltdm


_TIMEOUT = 30  # seconds, connect and read timeouts for driver requests

# Retries of the den_apx driver requests (omni2_hourly, kyoto_dst_rt,
# f107_recent): connection errors, read timeouts and 5xx answers are retried
# 3 times with exponential backoff; after that a 5xx response is returned and
# raise_for_status() raises requests.HTTPError as before.
_RETRY = dict(total=3, backoff_factor=1, status_forcelist=(500, 502, 503, 504),
              allowed_methods=frozenset({'GET', 'HEAD'}), raise_on_status=False)


def _make_session(**retry):
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    s = requests.Session()
    adapter = HTTPAdapter(max_retries=Retry(**{**_RETRY, **retry}))
    s.mount('http://', adapter)
    s.mount('https://', adapter)
    return s


_SESSION = _make_session()


# TODO I think this should be it's own submodule
# TODO it could get quite big as we use more datasets

# Timeouts (seconds) of the den_fx downloads. Every request below passes an
# explicit timeout; den_fx.fx_feat also keeps socket.setdefaulttimeout(30) for
# third-party code (EUVpy) that does not pass one.
DL_TIMEOUT = (10, 60)        # dl_file/dl_file2: (connect, read between chunks)
FISM_TIMEOUT = 60            # fism_flare_day: one daily .sav file
OMNI_TIMEOUT = (30, 300)     # omni: one yearly 5-min file (~70 MB); the first value also
                             # bounds the wait for the response headers (as the old 30 s socket default)

REPLACE_TRIES = 10           # replace_file: attempts on PermissionError


def replace_file(src, dst, tries: int=REPLACE_TRIES):
    """os.replace(src, dst), retried on PermissionError.

    On Windows a file that is open in another process (another Python
    session, an HDF viewer, a virus scanner) cannot be replaced for a moment;
    the replace is retried ``tries`` times with a short pause before a
    PermissionError with an explanation is raised.
    """
    import time
    last = None
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError as err:
            last = err
            if i < tries - 1:
                time.sleep(min(0.3 * (i + 1), 1.0))
    raise PermissionError(
        f'could not replace {dst} ({tries} attempts): another process may have the '
        f'file open. Close it and retry. ({last})') from last


def write_hdf_atomic(df, path, key: str, **kwargs):
    """Write ``df`` to the HDF file ``path`` (only ``key``) without ever
    leaving a partial file.

    The frame is written to a temporary file in the same folder, flushed to
    disk and then moved over ``path`` (:func:`replace_file`). If anything
    fails the temporary file is removed and ``path`` is unchanged.
    ``kwargs`` go to ``DataFrame.to_hdf`` (e.g. format='table', complevel=2).
    """
    import tempfile
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        df.to_hdf(tmp, key=key, mode='w', **kwargs)
        with open(tmp, 'rb+') as f:
            os.fsync(f.fileno())
        replace_file(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def file_md5(path, chunk: int=8 * 1024 * 1024) -> str:
    """md5 hex digest of a file."""
    import hashlib
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def zenodo_md5(record_url: str, name: str, timeout: float=15):
    """md5 of the file ``name`` of a Zenodo record, from the Zenodo REST API.

    Parameters
    ----------
    record_url : str
        Record link, e.g. mltdm.c_dat['zenodo'] (https://zenodo.org/records/NNN/)
        or the DOI link (https://doi.org/10.5281/zenodo.NNN).
    name : str
        File name in the record.

    Returns
    -------
    The md5 hex digest, or None if the record or the file cannot be found
    (offline, unknown link, no md5 checksum).
    """
    import re
    m = re.search(r'/records?/(\d+)', str(record_url)) or re.search(r'zenodo\.(\d+)', str(record_url))
    if not m:
        return None
    try:
        r = requests.get(f'https://zenodo.org/api/records/{m.group(1)}', timeout=timeout)
        r.raise_for_status()
        for f in r.json().get('files', []):
            if f.get('key') == name or f.get('filename') == name:
                ck = str(f.get('checksum', ''))
                return ck.split(':', 1)[1] if ck.startswith('md5:') else None
    except (requests.exceptions.RequestException, ValueError, KeyError, TypeError):
        return None
    return None


def _download(url, filename, timeout, progress):
    """Stream ``url`` to ``filename`` through ``filename.part``.

    The size is checked against Content-Length when the server gives it for
    the unencoded body; the .part file is moved over ``filename`` only when
    complete and is removed on any failure, so ``filename`` is either the
    complete download or unchanged.
    """
    path = pathlib.Path(filename).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')

    r = requests.get(url, stream=True, allow_redirects=True, timeout=timeout)
    try:
        if r.status_code != 200:
            r.raise_for_status()  # Will only raise for 4xx codes, so...
            raise RuntimeError(f"Request to {url} returned status code {r.status_code}")
        encoded = bool(r.headers.get('Content-Encoding'))
        file_size = int(r.headers.get('Content-Length', 0) or 0)
        # Content-Length is the size of the encoded (compressed) body
        expected = file_size if (file_size and not encoded) else None

        # if requests couldn't get file size drop encoding to get it
        # (only used for the progress bar)
        if file_size == 0 or encoded:
            try:
                rs = requests.head(url, headers={'Accept-Encoding': None},
                                   allow_redirects=True, timeout=timeout)
                file_size = int(rs.headers.get('Content-Length', 0) or 0)
            except requests.exceptions.RequestException:
                file_size = 0

        n = 0
        try:
            with progress(file_size) as pbar, part.open('wb') as f:
                for data in r.iter_content(1024 * 1024):
                    if data:
                        f.write(data)
                        n += len(data)
                        pbar.update(len(data))
            if expected is not None and n != expected:
                raise IOError(f'Incomplete download of {url}: {n} of {expected} bytes')
            replace_file(part, path)
        except BaseException:
            try:
                os.remove(part)
            except OSError:
                pass
            raise
    finally:
        r.close()


def dl_file(url, filename, timeout=DL_TIMEOUT):
    """Download ``url`` to ``filename`` with a progress bar.

    The data go to ``filename.part`` first, which replaces ``filename`` only
    when the download is complete (size checked against Content-Length when
    known); on failure the .part file is removed and an existing
    ``filename`` is left unchanged. ``timeout``: requests (connect, read)
    timeout in seconds.
    """
    desc_post = f'Downloading: {url} to {filename}'

    def progress(file_size):
        desc = "(Unknown total file size)" if file_size == 0 else ""
        return tqdm(total=file_size or None, unit="B", unit_scale=True, desc=desc,
                    postfix=desc_post, position=0, leave=True)

    _download(url, filename, timeout, progress)


def dl_file2(url, filename, timeout=DL_TIMEOUT):
    """Same as :func:`dl_file` (other progress bar layout)."""
    def progress(file_size):
        desc = "(Unknown total file size)" if file_size == 0 else ""
        return tqdm(total=file_size, unit="B", unit_scale=True, desc=desc, position=0, leave=True)

    _download(url, filename, timeout, progress)


def fism_flare(http_path: str=mltdm.c_dat['fism_flare'],
               data_path: str=mltdm.c_dat['data_dir'],
               rcols: list=None):
    
    flare_f = 'flare_bands.nc'
    http_f = urljoin(http_path, flare_f)
    local_f = os.path.join(data_path, flare_f)
    
    if not os.path.exists(local_f):
        print(f'Downloading {http_f}')
        dl_file(http_f, local_f)
       
    print(f'Loading: {local_f}')
    dat = nc.Dataset(local_f)
    #with requests.get(http_f,stream=True) as r:
    #    dat = nc.Dataset('in-mem-file', mode='r', memory=r.content)    
    
    wvlen = np.array(dat.variables['wavelength'][:]) # median wavelengt
    wvbwd = np.array(dat.variables['band_width'][:]) # wavelength bandwidth
    ddoy = np.array(dat.variables['date'][:]) # day of year
    sec = np.array(dat.variables['date_sec'][:]) # second of day
    ssi = np.array(dat.variables['ssi'][:]) # Solar Spectral Irridance
    
    dat.close()
    
    #ssi is a 3D array
    # [doy,sec of day, wavelength]
    # need to unravel it as well 
    # as the time index

    # loop over all days and all seconds in 
    # days and generate a single dimension time index
    tt = pd.to_datetime(ddoy,format='%Y%j')
    dt = pd.to_timedelta(sec,unit='seconds')
    
    t_i = [x+y for x in tt for y in dt]

    # unravel ssi 
    df = pd.DataFrame()
    df['DateTime'] = t_i
    for i in np.arange(0,wvlen.shape[0]):
        df[f'{round(wvlen[i]*1000)}_{i:02}'] = ssi[:,:,i].flatten()

    desc = {'data':'Solar Spectral Irridance Stan Bands, fism2 from LISIRD', 
            'units':'photons/cm^2/s',
            'url':'https://lasp.colorado.edu/lisird/',
            'wave lengths (nm)':wvlen, 'wavelength bandwidth (nm)':wvbwd,
            'columns titles':'wave legnth*1000'}
    
    # TODO check if values are actually in columns
    if rcols:
        df=df[rcols]
    
    return df, desc


def _readsav_url(url, data_path, timeout=FISM_TIMEOUT):
    """readsav() of a downloaded .sav file; None (with a message) if it cannot be downloaded.

    The file goes to its own temporary file in ``data_path``, removed afterwards.
    A 404 (day not yet published) is skipped silently, as before.
    """
    import tempfile
    os.makedirs(data_path, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='fism_', suffix='.sav', dir=data_path)
    os.close(fd)
    try:
        try:
            with urlopen(url, timeout=timeout) as r, open(tmp, 'wb') as f:
                shutil.copyfileobj(r, f)
        except urllib.error.HTTPError as err:
            if err.code != 404:
                print(f'Could not download {url}: HTTP {err.code} {err.reason}; skipping')
            return None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            print(f'Could not download {url} ({err}); skipping')
            return None
        return readsav(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def fism_flare_day(http_path: str=mltdm.c_dat['fism_flare'],
                   data_path: str=mltdm.c_dat['data_dir'],
                   sdate: str='2024-01-01', edate: str='2024-01-02',
                   rcols: list=None):
    """FISM2 flare-band daily files (FISM_bands_YYYYDDD_v02_01.sav) from sdate to edate.

    A file found in ``data_path/YYYY/`` is read from there; otherwise it is
    downloaded (timeout :data:`FISM_TIMEOUT` s) into a temporary file in
    ``data_path`` that is removed after reading. Days that are not available
    (404, not yet published) are skipped silently; days that fail otherwise
    (HTTP error, unreachable server, timeout) are skipped with a message.

    Returns
    -------
    Pandas dataframe with DateTime (rounded to the minute) and one column per
    band (``rcols`` if given). If no day could be read the frame is empty,
    with the columns ``rcols`` (or just DateTime).
    """
    pre = 'FISM_bands_'
    suf = '_v02_01.sav'

    d_ser = pd.date_range(start=sdate, end=edate, freq='1D')
    fn_http = [urljoin(http_path,
                       f'{x.year}/{pre}{x.year}{x.day_of_year:03}{suf}')
               for x in d_ser]
    fn_local = [os.path.join(data_path,
                       f'{x.year}',
                       f'{pre}{x.year}{x.day_of_year:03}{suf}')
                for x in d_ser]

    frames = []
    print(f'Download and loading daily save files from {sdate}-{edate}')
    for fn_l, fn_w in tqdm(zip(fn_local, fn_http), total=len(fn_local)):
        df_i = pd.DataFrame()

        if os.path.exists(fn_l):
            dat = readsav(fn_l)
        else:
            dat = _readsav_url(fn_w, data_path)
            if dat is None:
                continue

        wvlen = dat['wavelength']
        ssi = dat['ssi']

        df_i['DateTime'] = pd.to_datetime(dat['jd'], unit='D',origin='julian')
        for i in np.arange(0,wvlen.shape[0]):
            df_i[f'{round(wvlen[i]*1000)}_{i:02}'] = ssi[:,i]

        frames.append(df_i)

    if not frames:
        cols = list(rcols) if rcols else ['DateTime']
        return pd.DataFrame({c: pd.Series(dtype='datetime64[ns]' if c == 'DateTime' else 'float64')
                             for c in cols})

    df_r = pd.concat(frames, ignore_index=True)
    df_r['DateTime'] = df_r['DateTime'].dt.round('1min')
    # TODO check if values are actually in columns
    if rcols:
        df_r=df_r[rcols]

    return df_r


def _omni_source(http_path, fname):
    """Full URL or local path of an OMNI file."""
    from urllib.parse import urlparse
    if urlparse(str(http_path)).scheme in ('http', 'https', 'ftp'):
        return urljoin(str(http_path).rstrip('/') + '/', fname), True
    return os.path.join(http_path, fname), False


def omni(http_path: str=mltdm.c_dat['omni'],
         sdate: str='2003', edate: str='2004',
         rcols: list=None):
    """OMNI high-resolution 5-min data (omni_5minYYYY.asc) for the years of sdate to edate.

    ``http_path`` is the directory URL (default mltdm.yaml 'omni') or a local
    folder holding the yearly files. URLs are read with requests (timeout
    :data:`OMNI_TIMEOUT`) into memory. A year that is not available (404 or
    missing local file) is skipped with a message as long as another year
    could be read; if none could be read FileNotFoundError is raised.

    Returns
    -------
    Pandas dataframe of all OMNI columns (``rcols`` if given) with DateTime;
    fill values are NaN.
    """
    sdate = pd.to_datetime(sdate)
    edate = pd.to_datetime(edate)
    d_ser = pd.date_range(start=f'{sdate.year}',
                          end=f'{edate.year}', freq='12MS')
    if d_ser.empty:
        d_ser = pd.date_range(start=f'{sdate.year}',
                              end=f'{sdate.year+1}', freq='12MS')

    fn = [_omni_source(http_path, f'omni_5min{x.year}.asc') for x in d_ser]

    # TODO maybe at this to a _utils.py and import so it's less messy?
    # col names and bad data values
    dcols = {'Year':None, 'DOY':None, 'Hour':None, 'Minute':None,
            'IMF_id':99, 'SW_id':99, 'IMF_pt':999, 'SW_pt':999,
            'Per_int':999, 'Timeshift':999999, 'RMS_Timeshift':999999,
            'RMS_PhaseFrontNormal':99.99, 'Time_btwn_observations':999999,
            'B':9999.99, 'Bx_GSEGSM':9999.99, 'By_GSE':9999.99, 'Bz_GSE':9999.99,
            'By_GSM':9999.99, 'Bz_GSM':9999.99, 'RMS_SD_B':9999.99,
            'RMS_SD_field_vector':9999.99, 'Vsw':99999.9, 'Vx_GSE':99999.9,
            'Vy_GSE':99999.9, 'Vz_GSE':99999.9, 'Prho':999.99,'Tp':9999999.,
            'dynP':99.99, 'Esw':999.99, 'Beta':999.99, 'AlfvenMach':999.9,
            'X(s/c), GSE':9999.99, 'Y(s/c), GSE':9999.99, 'Z(s/c), GSE':9999.99,
            'BSN location, Xgse':9999.99, 'BSN location, Ygse':9999.99, 'BSN location, Zgse':9999.99,
            'AE':99999, 'AL':99999, 'AU':99999, 'SYM_D index':99999, 'SYM_H index':99999,
            'ASY_D index':99999, 'ASY_H index':99999, 'PC index':999.99, 'Na_Np Ratio':9.999,
            'MagnetosonicMach':99.9, 'Goes Proton flux (>10 MeV)':99999.99,
            'Goes Proton flux (>30 MeV)':99999.99, 'Goes Proton flux (>60 MeV)':99999.99}

    # columns which hold dates
    dates = ['Year','DOY','Hour','Minute']

    # read data in chunks so that we can have a progess bar
    # this only marginally slows things down
    ll = 1000 # number of lines to read in at a time
    nl = 105121 # number of lines in each file
    ni = int(nl*len(fn)/ll)+1 # number of itterations

    om_dat = []
    missing = []

    with tqdm(total=ni) as pbar:
        for f, is_url in fn:
            if is_url:
                r = requests.get(f, timeout=OMNI_TIMEOUT)
                if r.status_code == 404:
                    print(f'{f} not found (404), skipping')
                    missing.append(f)
                    continue
                r.raise_for_status()
                src = StringIO(r.text)
            else:
                if not os.path.isfile(f):
                    print(f'{f} not found, skipping')
                    missing.append(f)
                    continue
                src = f
            for df_ch in pd.read_csv(
                    src, sep=r'\s+', engine='python',
                    names=list(dcols.keys()),header=None,
                    on_bad_lines='skip', chunksize=ll):

                om_dat.append(df_ch)
                pbar.update(1)

    if not om_dat:
        raise FileNotFoundError(f'No OMNI 5-min data found: {", ".join(missing)}')

    om_dat = pd.concat(om_dat,ignore_index=True)

    # replace missing or bad data with NaN's
    for k, kval in dcols.items():
        if kval is None:
            continue
        om_dat.loc[om_dat[k] == kval, k] = np.nan

    # create a datetime index
    dv = om_dat.loc[:,dates].astype('int32')
    om_dat['DateTime'] = (pd.to_datetime(dv['Year'].astype(str), format='%Y')
                          + pd.to_timedelta(dv['DOY'] - 1, unit='D')
                          + pd.to_timedelta(dv['Hour'], unit='h')
                          + pd.to_timedelta(dv['Minute'], unit='min')).astype('datetime64[ns]')

    # TODO check if values are actually in columns
    if rcols:
        om_dat = om_dat[rcols]

    return om_dat

def stream_kyoto_dst(url: str, session=None):
    """Stream Kyoto DST data

    Parameters
    ----------
    url : str
        URL for Kyoto Dst data 
    session : requests.Session, optional
        Session used for the request (default: a plain ``requests.get``).

    Returns
    -------
    Pandas dataframe with Datetime and Dst.
    """    
    return pd.concat(_kyoto_frames(url, session), ignore_index=True)


def _kyoto_frames(url, session=None):
    """Daily DataFrames (DateTime, DST strings) of a Kyoto Dst file; [] if it holds no data."""
    id = (0,3)
    year_yy = (3,5)
    month = (5,7)
    day = (8,10)
    year_xx = (14,16)
    dat = [(20,24),(24,28),(28,32),(32,36),(36,40),(40,44),(44,48),(48,52),
        (52,56),(56,60),(60,64),(64,68),(68,72),(72,76),(76,80),(80,84),(84,88),
        (88,92),(92,96),(96,100),(100,104),(104,108),(108,112),(112,116)]
    avg = (116,120)


    l_df = []

    get = session.get if session is not None else requests.get
    with get(url, stream=True, timeout=_TIMEOUT) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                line = line.decode('utf-8')
                if line[0] == '[':
                    break
                id_val = line[slice(*id)]
                yr = line[slice(*year_xx)]+line[slice(*year_yy)]
                mm = line[slice(*month)]
                dd = line[slice(*day)]
                dst = [line[slice(*s)] for s in dat]

                tr = pd.date_range(start=f'{yr}-{mm}-{dd}', periods=24, freq='h')

                l_df.append(pd.DataFrame({'DateTime':tr,'DST':dst}))

    return l_df


# ---------------------------------------------------------------------------
# den_apx drivers: OMNI2 hourly (archive), Kyoto real-time Dst and recent
# F10.7 (near-real-time). Nothing here writes data files to disk.
# ---------------------------------------------------------------------------

# OMNI2 hourly (low_res_omni/omni2_YYYY.dat): 55 whitespace separated words
# per line. 0-based word index and fill value of the columns we read, as in
# omni2.text and DataIO's data_io.omni.get_1h (used to train den_apx).
# Values >= fill are missing.
_OMNI2_NWORDS = 55
_OMNI2_COLS = {'Dst': (40, 99999.),   # word 41, nT
               'F107': (50, 999.9)}   # word 51, sfu (daily value repeated each hour)



def _omni2_cols(cols):
    cols = [cols] if isinstance(cols, str) else list(cols)
    bad = [c for c in cols if c not in _OMNI2_COLS]
    if bad:
        raise ValueError(f'Unknown OMNI2 column(s) {bad}; '
                         f'available: {list(_OMNI2_COLS)}')
    return cols


def _parse_omni2(data, cols=('Dst', 'F107')):
    """Parse the text of an OMNI2 hourly file (omni2_YYYY.dat).

    Parameters
    ----------
    data : str or bytes
        Content of the file.
    cols : sequence of str
        Columns to return, from 'Dst' and 'F107'.

    Returns
    -------
    Pandas dataframe with DateTime (start of hour, naive UTC) and the
    requested columns as float; fill values (>= fill) are NaN.
    """
    cols = _omni2_cols(cols)
    if isinstance(data, (bytes, bytearray)):
        data = data.decode('ascii', errors='replace')

    first = next((ln for ln in data.splitlines() if ln.strip()), None)
    if first is None:
        return pd.DataFrame({'DateTime': pd.Series(dtype='datetime64[ns]'),
                             **{c: pd.Series(dtype='float64') for c in cols}})
    if len(first.split()) != _OMNI2_NWORDS:
        raise ValueError(f'Not an OMNI2 hourly file: expected {_OMNI2_NWORDS} '
                         f'words per line, found {len(first.split())}')

    idx = [_OMNI2_COLS[c][0] for c in cols]
    dat = pd.read_csv(StringIO(data), sep=r'\s+', header=None,
                      usecols=[0, 1, 2] + idx)

    out = pd.DataFrame()
    out['DateTime'] = (pd.to_datetime(dat[0].astype(str), format='%Y')
                       + pd.to_timedelta(dat[1] - 1, unit='D')
                       + pd.to_timedelta(dat[2], unit='h')).astype('datetime64[ns]')
    for c in cols:
        i, fill = _OMNI2_COLS[c]
        v = dat[i].astype('float64')
        out[c] = v.where(v < fill)

    return out


def omni2_hourly(sdate, edate, cols=('Dst', 'F107'),
                 http_path: str=None, local_dir: str=None):
    """Hourly OMNI2 Dst and F10.7, the archive drivers of den_apx.

    Each yearly file omni2_YYYY.dat is streamed into memory and parsed; it
    is never written to disk. With ``local_dir`` the yearly files are read
    from a local folder instead (e.g. a local OMNI mirror).

    Parameters
    ----------
    sdate, edate : str or datetime
        Start and end time; rows with sdate <= DateTime <= edate are returned.
    cols : sequence of str, optional
        Columns to return, from 'Dst' and 'F107'.
    http_path : str, optional
        Directory URL of the OMNI2 files, by default mltdm.yaml 'omni2' or
        https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/
    local_dir : str, optional
        Folder holding omni2_YYYY.dat files; if given nothing is downloaded.

    Returns
    -------
    Pandas dataframe with DateTime (start of the hour, naive UTC) and the
    requested columns; fill values are NaN. Years without a file (e.g. the
    future) are skipped with a message.
    """
    cols = _omni2_cols(cols)
    if http_path is None:
        http_path = mltdm.c_dat.get(
            'omni2', 'https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/')
    if not http_path.endswith('/'):
        http_path = http_path + '/'

    sdate = pd.to_datetime(sdate)
    edate = pd.to_datetime(edate)
    years = range(sdate.year, edate.year + 1)

    om_dat = []
    src = local_dir if local_dir else http_path
    print(f'Loading OMNI2 hourly {sdate.year}-{edate.year} from {src}')
    for yr in tqdm(years, total=len(years)):
        fn = f'omni2_{yr}.dat'
        if local_dir:
            path = pathlib.Path(local_dir) / fn
            if not path.is_file():
                print(f'{path} not found, skipping {yr}')
                continue
            om_dat.append(_parse_omni2(path.read_bytes(), cols))
            continue

        url = urljoin(http_path, fn)
        try:
            r = _SESSION.get(url, timeout=_TIMEOUT)
        except (requests.exceptions.Timeout,
                requests.exceptions.ConnectionError) as err:
            raise RuntimeError(
                f'Could not reach {url} ({type(err).__name__}). If the server '
                f'is unreachable, pass local_dir= a folder with omni2_YYYY.dat '
                f'files.') from err
        if r.status_code == 404:
            print(f'{url} not found (404), skipping {yr}')
            continue
        r.raise_for_status()
        om_dat.append(_parse_omni2(r.content, cols))

    if not om_dat:
        return _parse_omni2('', cols)
    om_dat = pd.concat(om_dat, ignore_index=True)
    om_dat = om_dat[(om_dat['DateTime'] >= sdate) &
                    (om_dat['DateTime'] <= edate)]

    return om_dat.reset_index(drop=True)


def kyoto_dst_rt(sdate, edate, base_url: str=None):
    """Kyoto WDC real-time (quick-look) hourly Dst.

    Builds the monthly URLs {base_url}/YYYYMM/dstYYMM.for.request and reads
    them with :func:`stream_kyoto_dst`. The real-time server only keeps the
    current and the previous month; other months (403/404) are skipped with
    a message. A month that fails otherwise (after retries), or whose file
    holds no data, is also skipped with a message; only if no month could be
    read and at least one failed is the error raised. The same layout serves
    provisional Dst, so
    base_url='https://wdc.kugi.kyoto-u.ac.jp/dst_provisional/' also works.

    Kyoto's 24 values per day are the hours 00-01, ..., 23-24 UT; they are
    labelled by the start of the hour (00..23), as in OMNI2.

    The real-time file also holds the hour in progress: a preliminary value
    for the current, incomplete hour is returned like the others. Callers that
    need completed hours only must drop it (den_apx's apx_feat keeps only
    completed hours).

    Parameters
    ----------
    sdate, edate : str or datetime
        Start and end time; rows with sdate <= DateTime <= edate are returned.
    base_url : str, optional
        By default mltdm.yaml 'kyoto_rt' or
        https://wdc.kugi.kyoto-u.ac.jp/dst_realtime/

    Returns
    -------
    Pandas dataframe with DateTime and Dst (float, nT); fill (9999), blank
    and future hours are NaN.
    """
    if base_url is None:
        base_url = mltdm.c_dat.get(
            'kyoto_rt', 'https://wdc.kugi.kyoto-u.ac.jp/dst_realtime/')
    if not base_url.endswith('/'):
        base_url = base_url + '/'

    sdate = pd.to_datetime(sdate)
    edate = pd.to_datetime(edate)
    months = pd.period_range(sdate, edate, freq='M')

    l_df, failed = [], []
    for p in tqdm(months, total=len(months)):
        url = urljoin(base_url, f'{p.strftime("%Y%m")}/dst{p.strftime("%y%m")}.for.request')
        try:
            frames = _kyoto_frames(url, session=_SESSION)
        except requests.exceptions.HTTPError as err:
            code = err.response.status_code if err.response is not None else None
            if code in (403, 404):
                print(f'{url} not available ({code}), skipping {p}')
                continue
            print(f'{url} failed ({err}), skipping {p}')
            failed.append(err)
            continue
        except (requests.exceptions.Timeout,
                requests.exceptions.ConnectionError) as err:
            print(f'Could not reach {url} ({type(err).__name__}), skipping {p}')
            failed.append(RuntimeError(f'Could not reach {url} ({type(err).__name__})'))
            failed[-1].__cause__ = err
            continue
        if not frames:
            print(f'{url} holds no data, skipping {p}')
            continue
        df = pd.concat(frames, ignore_index=True)
        dst = pd.to_numeric(df['DST'].str.strip(), errors='coerce').astype('float64')
        l_df.append(pd.DataFrame({'DateTime': df['DateTime'].astype('datetime64[ns]'),
                                  'Dst': dst.where(dst.abs() < 9999)}))

    if not l_df:
        if failed:
            raise failed[0]
        return pd.DataFrame({'DateTime': pd.Series(dtype='datetime64[ns]'),
                             'Dst': pd.Series(dtype='float64')})
    out = pd.concat(l_df, ignore_index=True)
    out = out[(out['DateTime'] >= sdate) & (out['DateTime'] <= edate)]

    return out.reset_index(drop=True)


def _parse_celestrak_sw(data, col='F10.7_ADJ'):
    """Parse CelesTrak SW-All.csv (or SW-Last5Years.csv) to daily F10.7.

    Returns
    -------
    Pandas dataframe with Date, F107 (the column ``col``) and type
    (F10.7_DATA_TYPE), observed rows (OBS) only.
    """
    if isinstance(data, (bytes, bytearray)):
        data = data.decode('utf-8', errors='replace')
    sw = pd.read_csv(StringIO(data), usecols=['DATE', col, 'F10.7_DATA_TYPE'])
    sw = sw[sw['F10.7_DATA_TYPE'].str.strip() == 'OBS']

    out = pd.DataFrame()
    out['Date'] = pd.to_datetime(sw['DATE'], format='%Y-%m-%d').astype('datetime64[ns]')
    out['F107'] = pd.to_numeric(sw[col], errors='coerce').astype('float64')
    out['type'] = sw['F10.7_DATA_TYPE'].str.strip()

    return out.dropna(subset=['F107']).reset_index(drop=True)


def f107_recent(sdate, edate, url: str=None, col: str='F10.7_ADJ'):
    """Recent daily F10.7 (observed values only) for den_apx.

    The source is CelesTrak's space-weather file, streamed into memory (no
    file is written). The default column F10.7_ADJ (flux adjusted to 1 AU)
    is the quantity in OMNI2, on which den_apx was trained; see
    docs/den_apx_f107_check.md. Interpolated (INT), predicted (PRD) and
    monthly predicted (PRM) rows are excluded.

    Parameters
    ----------
    sdate, edate : str or datetime
        Rows with sdate <= Date <= edate are returned (dates at 00:00).
    url : str, optional
        By default mltdm.yaml 'f107_rt' or
        https://celestrak.org/SpaceData/SW-All.csv
    col : str, optional
        CelesTrak column to return as F107, F10.7_ADJ (default) or F10.7_OBS.

    Returns
    -------
    Pandas dataframe with Date, F107 (sfu) and type ('OBS').
    """
    if url is None:
        url = mltdm.c_dat.get('f107_rt', 'https://celestrak.org/SpaceData/SW-All.csv')
    sdate = pd.to_datetime(sdate)
    edate = pd.to_datetime(edate)

    print(f'Loading F10.7 from {url}')
    try:
        with _SESSION.get(url, stream=True, timeout=_TIMEOUT) as r:
            r.raise_for_status()
            # Content-Length is the compressed size if the server compresses
            size = None if r.headers.get('Content-Encoding') else (
                int(r.headers.get('Content-Length', 0)) or None)
            buf = bytearray()
            with tqdm(total=size, unit='B', unit_scale=True, leave=True) as pbar:
                for chunk in r.iter_content(64 * 1024):
                    buf.extend(chunk)
                    pbar.update(len(chunk))
    except (requests.exceptions.Timeout,
            requests.exceptions.ConnectionError) as err:
        raise RuntimeError(f'Could not reach {url} ({type(err).__name__})') from err

    out = _parse_celestrak_sw(bytes(buf), col=col)
    out = out[(out['Date'] >= sdate) & (out['Date'] <= edate)]

    return out.reset_index(drop=True)
