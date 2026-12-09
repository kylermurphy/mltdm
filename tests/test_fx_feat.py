"""den_fx feature handling (mltdm.den_fx.fx_feat), offline with a synthetic feature file."""
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skops")
pytest.importorskip("EUVpy")

import fx_synth as fs  # noqa: E402

pytestmark = pytest.mark.usefixtures("fx_data_dir")


@pytest.fixture
def ff():
    from mltdm.den_fx import fx_feat
    return fx_feat


@pytest.fixture
def no_append(ff, monkeypatch):
    calls = []

    def _append(edate=None):
        calls.append(edate)
        raise AssertionError("append_feat must not be called")
    monkeypatch.setattr(ff, "append_feat", _append)
    return calls


def _stored(path):
    return pd.read_hdf(path)


# --- load_feat ------------------------------------------------------------------

def test_load_feat_no_args_whole_file(ff, no_append):
    df = ff.load_feat()
    raw = fs.make_feat_frame()
    assert len(df) == len(raw)
    assert list(df.columns) == ['DateTime'] + fs.FISM_COLS + ['SYM_H index', 'AE']
    ok = raw[fs.FISM_COLS[0]] > 0
    np.testing.assert_allclose(df.loc[ok, '1300_02'], np.log10(raw.loc[ok, '1300_02']))
    assert np.isneginf(df.loc[df['DateTime'] == fs.ZERO_FISM_TIME, fs.ZERO_FISM_COL]).all()


def test_load_feat_sdate_only_single_rounded_row(ff, no_append):
    df = ff.load_feat(sdate='2005-08-24 12:02:00')
    assert len(df) == 1
    assert df['DateTime'].iloc[0] == pd.Timestamp('2005-08-24 12:00:00')
    # also with prelim (no preliminary data without edate)
    df = ff.load_feat(sdate='2005-08-24 12:02:00', prelim=True)
    assert len(df) == 1


def test_load_feat_range_inside_file(ff, no_append):
    df = ff.load_feat(sdate=fs.WIN_S, edate=fs.WIN_E)
    assert len(df) == 7
    assert df['DateTime'].min() == pd.Timestamp(fs.WIN_S)


def test_load_feat_update_flag(ff, monkeypatch, fx_data_dir):
    calls = []

    def _append(edate=None):
        calls.append(edate)
        return pd.read_hdf(fx_data_dir / 'fx_den_feat.hdf')
    monkeypatch.setattr(ff, "append_feat", _append)
    df = ff.load_feat(sdate='2005-08-25 12:00', edate='2005-08-28 00:00', update=False)
    assert calls == []
    assert df['DateTime'].max() == pd.Timestamp(fs.SYN_END)
    df2 = ff.load_feat(sdate='2005-08-25 12:00', edate='2005-08-28 00:00')
    assert calls == ['2005-08-28 00:00']
    pd.testing.assert_frame_equal(df.reset_index(drop=True), df2)


def test_load_feat_missing_file_falls_back_to_create(ff, monkeypatch, fx_data_dir, capsys):
    os.remove(fx_data_dir / 'fx_den_feat.hdf')
    from mltdm import io

    def _dl(url, filename):
        raise IOError("offline")
    monkeypatch.setattr(io, "dl_file", _dl)
    monkeypatch.setattr(ff, "create_feat", lambda: fs.write_feat_file(fx_data_dir))
    df = ff.load_feat(sdate=fs.WIN_S, edate=fs.WIN_E)
    assert len(df) == 7
    out = capsys.readouterr().out
    assert "Could not download the feature file" in out and "Building it" in out


# --- append_feat ----------------------------------------------------------------

def _fake_sources(monkeypatch, ff, t0, t1, symh_until, fail=False):
    """io.fism_flare_day / io.omni stand-ins with new data t0..t1 (5 min);
    SYM-H valid up to symh_until, NaN after."""
    from mltdm import io
    seen = {}

    def fism_day(sdate=None, edate=None, rcols=None, **k):
        seen['fism'] = (sdate, edate)
        if fail:
            raise OSError("server down")
        t = pd.date_range(t0, t1, freq='5min')
        d = {'DateTime': t}
        for i, c in enumerate(fs.FISM_COLS):
            d[c] = 1e9 + i + np.arange(len(t))
        return pd.DataFrame(d)[rcols]

    def omni(sdate=None, edate=None, rcols=None, **k):
        seen['omni'] = (sdate, edate)
        t = pd.date_range(t0, t1, freq='5min')
        sym = np.where(t <= pd.Timestamp(symh_until), -20., np.nan)
        return pd.DataFrame({'DateTime': t, 'SYM_H index': sym, 'AE': 50.})[rcols]
    monkeypatch.setattr(io, "fism_flare_day", fism_day)
    monkeypatch.setattr(io, "omni", omni)
    return seen


def test_append_feat_only_up_to_last_valid_symh(ff, monkeypatch, fx_data_dir):
    path = fx_data_dir / 'fx_den_feat.hdf'
    before = _stored(path)
    seen = _fake_sources(monkeypatch, ff, '2005-08-25 00:00', '2005-08-27 23:55',
                         symh_until='2005-08-27 06:00')
    new = ff.append_feat(edate='2005-08-28')
    assert seen['fism'][0] == '2005-08-25'          # day of the last valid SYM-H
    stored = _stored(path)
    pd.testing.assert_frame_equal(new, stored)
    assert stored['DateTime'].max() == pd.Timestamp('2005-08-27 06:00')
    assert stored['DateTime'].is_monotonic_increasing and not stored['DateTime'].duplicated().any()
    # existing rows never change
    pd.testing.assert_frame_equal(stored.iloc[:len(before)].reset_index(drop=True), before)
    assert not any(p.name.endswith('.tmp') for p in fx_data_dir.iterdir())


def test_append_feat_replaces_nan_tail(ff, monkeypatch, fx_data_dir):
    path = fx_data_dir / 'fx_den_feat.hdf'
    raw = fs.make_feat_frame()
    raw.loc[raw['DateTime'] > '2005-08-25 18:00', ['SYM_H index', 'AE']] = np.nan
    fs.write_feat_file(fx_data_dir, raw)
    _fake_sources(monkeypatch, ff, '2005-08-25 00:00', '2005-08-26 12:00',
                  symh_until='2005-08-26 12:00')
    ff.append_feat(edate='2005-08-27')
    stored = _stored(path)
    head = stored[stored['DateTime'] <= '2005-08-25 18:00'].reset_index(drop=True)
    pd.testing.assert_frame_equal(head, raw[raw['DateTime'] <= '2005-08-25 18:00'].reset_index(drop=True))
    tail = stored[stored['DateTime'] > '2005-08-25 18:00']
    assert tail['SYM_H index'].notna().all()
    assert stored['DateTime'].max() == pd.Timestamp('2005-08-26 12:00')


def test_append_feat_download_failure_keeps_file(ff, monkeypatch, fx_data_dir, capsys):
    path = fx_data_dir / 'fx_den_feat.hdf'
    mtime = os.path.getmtime(path)
    _fake_sources(monkeypatch, ff, '2005-08-25', '2005-08-26', '2005-08-26', fail=True)
    out = ff.append_feat(edate='2005-08-28')
    assert len(out) == len(fs.make_feat_frame())
    assert os.path.getmtime(path) == mtime
    assert "Could not download new feature data" in capsys.readouterr().out


def test_append_feat_no_new_symh_no_write(ff, monkeypatch, fx_data_dir):
    path = fx_data_dir / 'fx_den_feat.hdf'
    mtime = os.path.getmtime(path)
    _fake_sources(monkeypatch, ff, '2005-08-25 00:00', '2005-08-27', symh_until='2005-08-01')
    ff.append_feat(edate='2005-08-28')
    assert os.path.getmtime(path) == mtime


def test_write_failure_leaves_no_partial_file(ff, monkeypatch, fx_data_dir):
    path = fx_data_dir / 'fx_den_feat.hdf'
    before = _stored(path)
    _fake_sources(monkeypatch, ff, '2005-08-25 00:00', '2005-08-27', symh_until='2005-08-27')
    from mltdm import io

    def boom(src, dst, tries=3):
        raise PermissionError("locked")
    monkeypatch.setattr(io, "replace_file", boom)
    with pytest.raises(PermissionError):
        ff.append_feat(edate='2005-08-28')
    pd.testing.assert_frame_equal(_stored(path), before)
    assert sorted(p.name for p in fx_data_dir.iterdir()) == ['fx_den_feat.hdf']


def test_create_feat_atomic(ff, monkeypatch, fx_data_dir):
    os.remove(fx_data_dir / 'fx_den_feat.hdf')
    from mltdm import io
    t = pd.date_range('2003-01-01', periods=50, freq='5min')
    fism = pd.DataFrame({'DateTime': t, **{c: 1e9 for c in fs.FISM_COLS}})
    monkeypatch.setattr(io, "fism_flare", lambda rcols=None, **k: (fism[rcols], {}))
    monkeypatch.setattr(io, "omni", lambda sdate=None, edate=None, rcols=None, **k:
                        pd.DataFrame({'DateTime': t, 'SYM_H index': -1., 'AE': 2.})[rcols])
    ff.create_feat()
    st = _stored(fx_data_dir / 'fx_den_feat.hdf')
    assert list(st.columns) == ['DateTime'] + fs.FISM_COLS + ['SYM_H index', 'AE']
    assert len(st) == 50
    assert sorted(p.name for p in fx_data_dir.iterdir()) == ['fx_den_feat.hdf']


# --- prelim ---------------------------------------------------------------------

@pytest.fixture
def fake_neuvac(ff, monkeypatch):
    class PI:
        @staticmethod
        def getCelestTrackInd(dateStart, dateEnd):
            t = pd.date_range(dateStart, dateEnd, freq='D') + pd.Timedelta('12h')   # as CelesTrak
            return t.to_pydatetime(), np.full(len(t), 150.), None, np.full(len(t), 140.)

        @staticmethod
        def getCLSF107(*a, **k):
            raise AssertionError("not expected")

    class NV:
        @staticmethod
        def neuvacEUV(f107, f107b, bands=None):
            return np.ones((len(f107), 23)) * np.asarray(f107)[:, None], None, None, None

    class SA:
        @staticmethod
        def spectralFlux(irr, wl):
            return irr * wl * 1e4

    monkeypatch.setattr(ff, "processIndices", PI)
    monkeypatch.setattr(ff, "neuvac", NV)
    monkeypatch.setattr(ff, "spectralAnalysis", SA)


def _kyoto(monkeypatch, calls, values=None):
    from mltdm import io

    def kyoto_dst_rt(sdate, edate, base_url=None):
        calls.append((pd.Timestamp(sdate), pd.Timestamp(edate)))
        t = pd.date_range(pd.Timestamp(sdate).floor('h'), pd.Timestamp(edate).ceil('h'), freq='h')
        dst = np.arange(len(t), dtype=float) - 50
        dst[-1] = np.nan                  # future / blank hour
        out = pd.DataFrame({'DateTime': t, 'Dst': dst})
        return out[(out['DateTime'] >= sdate) & (out['DateTime'] <= edate)].reset_index(drop=True)
    monkeypatch.setattr(io, "kyoto_dst_rt", kyoto_dst_rt)


def _no_omni(monkeypatch):
    from mltdm import io

    def omni(*a, **k):
        raise FileNotFoundError("no OMNI")
    monkeypatch.setattr(io, "omni", omni)


@pytest.mark.parametrize("sdate,edate", [
    ('2026-11-15', '2026-12-09 10:00'),   # spans months (ks's month was skipped before)
    ('2027-01-02', '2027-01-05'),         # January (month=0 before)
    ('2026-03-31', '2026-03-31 12:00'),   # 31st (day out of range before)
])
def test_load_prelim_feat_kyoto(ff, monkeypatch, fake_neuvac, sdate, edate):
    calls = []
    _no_omni(monkeypatch)
    _kyoto(monkeypatch, calls)
    df = ff.load_prelim_feat(sdate=sdate, edate=edate)
    assert calls == [(pd.Timestamp(sdate), pd.Timestamp(edate))]
    assert list(df.columns) == ['DateTime', 'SYM_H index', 'AE'] + fs.FISM_COLS
    assert df['DateTime'].min() > pd.Timestamp(sdate)
    assert df['DateTime'].max() <= pd.Timestamp(edate)
    assert df['SYM_H index'].notna().all() and df['AE'].isna().all()
    assert df['1300_02'].notna().all()
    # hourly rows of the whole range, starting in sdate's month
    assert len(df) == int((pd.Timestamp(edate) - pd.Timestamp(sdate)) / pd.Timedelta('1h')) - 1


def test_load_prelim_feat_omni_then_kyoto(ff, monkeypatch, fake_neuvac):
    from mltdm import io
    calls = []
    _kyoto(monkeypatch, calls)
    t = pd.date_range('2026-12-01', '2026-12-02', freq='5min')

    def omni(sdate=None, edate=None, rcols=None, **k):
        return pd.DataFrame({'DateTime': t, 'SYM_H index': -5., 'AE': 30.})
    monkeypatch.setattr(io, "omni", omni)
    df = ff.load_prelim_feat(sdate='2026-12-01 00:00', edate='2026-12-03 00:00')
    assert calls == [(t[-1], pd.Timestamp('2026-12-03 00:00'))]
    assert (df.loc[df['DateTime'] <= t[-1], 'AE'] == 30.).all()
    assert df['DateTime'].is_monotonic_increasing


def test_load_feat_prelim_fills_nan_and_dedups_boundary(ff, monkeypatch, fake_neuvac, fx_data_dir):
    from mltdm import io
    calls = []
    _kyoto(monkeypatch, calls)
    t = pd.date_range('2005-08-24', '2005-08-26 06:00', freq='5min')

    def omni(sdate=None, edate=None, rcols=None, **k):
        return pd.DataFrame({'DateTime': t, 'SYM_H index': 7., 'AE': 70.})
    monkeypatch.setattr(io, "omni", omni)

    def _append(edate=None):
        return pd.read_hdf(fx_data_dir / 'fx_den_feat.hdf')
    monkeypatch.setattr(ff, "append_feat", _append)

    df = ff.load_feat(sdate='2005-08-24 12:00', edate='2005-08-26 12:00', prelim=True)
    # the NaN SYM-H row is filled from OMNI (AE too)
    row = df[df['DateTime'] == fs.NAN_SYMH_TIME]
    assert row['SYM_H index'].iloc[0] == 7. and row['AE'].iloc[0] == 70.
    # no duplicated times; archive row wins at the boundary
    assert not df['DateTime'].duplicated().any()
    last = df[df['DateTime'] == pd.Timestamp(fs.SYN_END)]
    raw = fs.make_feat_frame().set_index('DateTime')
    assert last['SYM_H index'].iloc[0] == raw.loc[pd.Timestamp(fs.SYN_END), 'SYM_H index']
    np.testing.assert_allclose(last['1300_02'].iloc[0], np.log10(raw.loc[pd.Timestamp(fs.SYN_END), '1300_02']))
    # preliminary rows after the file, up to edate
    assert df['DateTime'].max() <= pd.Timestamp('2005-08-26 12:00')
    assert (df['DateTime'] > pd.Timestamp(fs.SYN_END)).sum() > 0


def test_repair_feat(ff, monkeypatch, fx_data_dir):
    from mltdm import io
    path = fx_data_dir / 'fx_den_feat.hdf'
    before = _stored(path)
    t = pd.date_range('2005-08-24', '2005-08-25', freq='5min')
    monkeypatch.setattr(io, "omni", lambda sdate=None, edate=None, rcols=None, **k:
                        pd.DataFrame({'DateTime': t, 'SYM_H index': 3., 'AE': 4.})[rcols])
    r = ff.repair_feat(dry_run=True)
    assert r == {'nan_rows': 1, 'filled': 1, 'written': False}
    pd.testing.assert_frame_equal(_stored(path), before)
    r = ff.repair_feat()
    assert r['written']
    after = _stored(path)
    i = after.index[after['DateTime'] == fs.NAN_SYMH_TIME][0]
    assert after.loc[i, 'SYM_H index'] == 3. and after.loc[i, 'AE'] == 4.
    pd.testing.assert_frame_equal(after.drop(index=i), before.drop(index=i))


def test_load_prelim_feat_drops_nonpositive_neuvac_day(ff, monkeypatch, fake_neuvac, capsys):
    """An implausible F10.7 of the current day gives NEUVAC 0: that day is
    ignored and its times use the previous day (no log10(0) = -inf)."""
    class NV:
        @staticmethod
        def neuvacEUV(f107, f107b, bands=None):
            irr = np.ones((len(f107), 23)) * np.asarray(f107)[:, None]
            irr[-2:, 2] = 0.            # last two days (incl. edate+1 padding day)
            return irr, None, None, None
    monkeypatch.setattr(ff, "neuvac", NV)
    calls = []
    _no_omni(monkeypatch)
    _kyoto(monkeypatch, calls)
    df = ff.load_prelim_feat(sdate='2026-12-07 00:00', edate='2026-12-09 16:00')
    assert (df['1300_02'] > 0).all()
    assert "Ignoring NEUVAC FISM2 estimates of 2 day(s)" in capsys.readouterr().out
