"""Record the den_fx golden snapshots used by tests/test_fx_golden.py.

The snapshots in this folder were recorded from the den_fx code BEFORE the
2026-12 fix/refactor (commit ed7e1a3) so that the refactored code can be
checked against the original outputs. Re-running this script records the
behaviour of the code currently installed; only do that on purpose.

Usage (satdrag environment, from the repository root):

    python tests/data/fx_golden/make_fx_golden.py            # stand-in model snapshots
    python tests/data/fx_golden/make_fx_golden.py --real     # also the real noAE model

The real-model part loads data_dir/fx_den_noAE_bz2.skops (1.4 GB, minutes).
The feature file used is a synthetic one written to a temporary folder; the
real data_dir/fx_den_feat.hdf is never read or written.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))          # tests/ (fx_synth)

import fx_synth as fs                              # noqa: E402
import mltdm                                       # noqa: E402

real = '--real' in sys.argv
model_dir = mltdm.c_dat['data_dir']

tmp = tempfile.mkdtemp(prefix='fx_golden_')
fs.write_feat_file(tmp)
mltdm.c_dat['data_dir'] = tmp

from mltdm.den_fx import fx_den as fx_den_mod      # noqa: E402
from mltdm.den_fx.fx_den import fx_den             # noqa: E402
from mltdm.den_fx import fx_feat                   # noqa: E402

out = {}
meta = {'predict_columns': {}, 'dtypes': {}}

ev = fx_feat.load_feat(sdate=fs.WIN_S, edate='2005-08-24 12:10:00')
m = fs.make_standin(fx_den)
event = ev[m.feat_cols + ['DateTime']]
for key, frame in [('grid_N', m.make_grid(event, north=True)),
                   ('grid_S', m.make_grid(event, north=False)),
                   ('grid_series', m.make_grid(event.iloc[1], north=True)),
                   ('geo_grid', m.make_geo_grid(event))]:
    out.update(fs.frame_to_npz_dict(frame, key))
    meta['dtypes'][key] = [str(d) for d in frame.dtypes]

for key, hemi, dropAE in [('mlt_N', 'North', True), ('mlt_S', 'South', True),
                          ('mlt_N_AE', 'North', False)]:
    m = fs.make_standin(fx_den, dropAE=dropAE)
    g = m.pred_den_mlt(sdate=fs.WIN_S, edate=fs.WIN_E, hemisphere=hemi)
    out.update(fs.frame_to_npz_dict(g, key))
    out.update(fs.frame_to_npz_dict(m.den, key + '_den'))
    meta['predict_columns'][key] = m.rfmod.last_columns
    meta['dtypes'][key] = [str(d) for d in g.dtypes]
    meta['dtypes'][key + '_X'] = m.rfmod.calls[-1]['dtypes']

m = fs.make_standin(fx_den)
g = m.pred_den_geo(sdate=fs.WIN_S, edate=fs.WIN_E)
out.update(fs.frame_to_npz_dict(g, 'geo'))
meta['predict_columns']['geo'] = m.rfmod.last_columns
meta['dtypes']['geo'] = [str(d) for d in g.dtypes]
meta['dtypes']['geo_X'] = m.rfmod.calls[-1]['dtypes']

m = fs.make_standin(fx_den)
spos = fs.orbit_positions()
o = m.pred_den_orb(spos)
out.update(fs.frame_to_npz_dict(o, 'orb'))
out.update(fs.frame_to_npz_dict(spos, 'orb_spos_after'))
meta['predict_columns']['orb'] = m.rfmod.last_columns
meta['dtypes']['orb'] = [str(d) for d in o.dtypes]

np.savez_compressed(HERE / 'fx_golden_standin.npz', **out)
(HERE / 'fx_golden_meta.json').write_text(json.dumps(meta, indent=1))
print('wrote', HERE / 'fx_golden_standin.npz')

if real:
    from skops.io import load as sio_load
    path = os.path.join(model_dir, mltdm.c_dat['fxnoAE_m'])
    print('loading', path)
    rf = sio_load(path, trusted=['sklearn.tree._tree.Tree'])
    X = fs.real_model_X()
    dens = rf.predict(X) * (10**-12)
    m = fs.make_standin(fx_den)
    m.rfmod = rf
    g = m.pred_den_mlt(sdate=fs.WIN_S, edate=fs.WIN_S, hemisphere='North')
    o = m.pred_den_orb(fs.orbit_positions())
    res = {'rows_den': dens, 'rows_columns': np.array(list(X.columns), dtype=str)}
    res.update(fs.frame_to_npz_dict(g, 'mlt_N'))
    res.update(fs.frame_to_npz_dict(o, 'orb'))
    np.savez_compressed(HERE / 'fx_golden_real_noAE.npz', **res)
    print('wrote', HERE / 'fx_golden_real_noAE.npz')
    print(dens)
