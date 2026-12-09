# mltdm
Machine-learning thermosphere density models:

* **`den_fx`**: random-forest density at 400 km, on polar magnetic-local-time and geographic grids and along orbits.
* **`den_apx`**: altitude-resolved density from 100 to 700 km (OH_sur), with nowcasts and forecasts up to 48 h.

Model files are on Zenodo ([10.5281/zenodo.15091330](https://doi.org/10.5281/zenodo.15091330)) and are downloaded by each submodule's `setup()`.

## Local Installation

Python 3.10–3.12.

1. **Install EUVpy from the fork** (den_fx needs it):

   ```
   pip install git+https://github.com/kylermurphy/EUVpy.git
   ```

   Use the fork at [kylermurphy/EUVpy](https://github.com/kylermurphy/EUVpy), not the PyPI or upstream package. The fork carries fixes to the F10.7 download code in `processIndices` (re-download when the file is out of date, network timeouts) that mltdm needs, and it does not force matplotlib's Qt5 backend. Only the Python part is needed. **You do not need gfortran or EUVpy's `install_heuvac.sh`**: HEUVAC, the Fortran model, is not used by mltdm. To edit EUVpy, clone the fork and run `pip install -e .` in it instead.
2. Clone this repo or download the zip, then in the root directory run `pip install -e .`. The `euvpy>=1.0.0` requirement is already met by the fork, so pip keeps it.
3. Create a local directory to hold the model data, e.g. `D:\mltdm`.
4. Point `data_dir` at that directory. You can edit the packaged `mltdm/mltdm.yaml`, or create `~/mltdm.yaml` holding only the keys you want to change: it overrides the packaged defaults. File paths must be absolute, not relative.
5. Run the setup of the models you use. Each downloads its files from Zenodo.

   ```python
   import mltdm.den_fx as den_fx
   den_fx.setup()        # a few minutes

   import mltdm.den_apx as den_apx
   den_apx.setup()       # about 830 MB
   ```

## den_fx: random-forest density at 400 km

`mltdm.den_fx` predicts the neutral density at 400 km with a random forest. Its inputs are four FISM2 EUV bands and SYM-H. Another model also uses AE. The example notebook is [Notebooks/RF_predict.ipynb](Notebooks/RF_predict.ipynb).

### Setup

```python
import mltdm.den_fx as den_fx
den_fx.setup()                 # download the files missing from data_dir
den_fx.setup(verify=True)      # also check the model files' md5 against Zenodo
den_fx.setup(force=True)       # download all three files again
```

Setup downloads the two model files (`fx_m` and `fxnoAE_m` in `mltdm.yaml`) and the feature file `fx_den_feat.hdf`. Downloads are atomic: an interrupted download never replaces a file.

### Examples

```python
from mltdm.den_fx import fx_den
m = fx_den(n_lat=30, n_mlt=24, dropAE=True)     # dropAE=False: the model with AE

pol = m.pred_den_mlt('2024-05-10 00:00', '2024-05-11 00:00', hemisphere='North')
m.plot_dpolar(pol, date='2024-05-10 22:00')
geo = m.pred_den_geo('2024-05-10 22:00')          # one time (rounded to 5 min)
m.plot_dgeo(geo)
orb = m.pred_den_orb(spos)    # spos: DataFrame with DateTime, SatLat (MLat), SatMagLT (MLT, h)
m.plot_dorbit(orb)
```

The feature file is extended automatically when a prediction needs later data: OMNI 5-min SYM-H and AE, and FISM2 flare bands. For times after the end of the file, or for stored rows without SYM-H, pass `prelim=True`. Those rows then use preliminary features: Kyoto real-time Dst, and NEUVAC estimates of the FISM2 bands computed from daily F10.7 with EUVpy.

* `den_fx.load_feat(sdate, edate, prelim=False, update=True)` returns the features.
* `mltdm.den_fx.fx_feat.repair_feat(dry_run=True)` reports stored rows without SYM-H. Without `dry_run`, it fills them from OMNI. It rewrites the feature file, so keep a copy first.
* `den_fx.clear_model_cache()` frees the loaded models.

## den_apx: altitude-resolved density (OH_sur)

`mltdm.den_apx` serves a new altitude dependent density model its predictions are equivalent to the model package that create them: golden tests in `tests/test_apx_model.py` require agreement in ln ρ to 1e-5. The model gives the density at any time, latitude and longitude, and at any altitude from 100 to 700 km. It can predict for points, orbits, geographic maps, solar-local-time polar maps, vertical profiles and altitude–latitude slices. The example notebook is [Notebooks/APX_predict.ipynb](Notebooks/APX_predict.ipynb).

**The model.** ln = natural log, ρ is in kg m⁻³, h is in km, and X holds 31 causal features from Dst, F10.7, time and position.

```
ln ρ(h, X) = μ(h) + Σ_{k=1..10} â_k(X) v_k(h)      PCA surrogate of NRLMSIS 2.1
           + δ_O(X) · f_O(h, X)                      oxygen-fraction correction
           + δ_H(X) · g(h)                           heating-mode correction, g(484 km) = 1
```

The coefficients â_k, b̂_j (in f_O), δ_O and δ_H are XGBoost models. **MSIS is not needed at run time.** There is one trained model set per forecast horizon τ ∈ {0, 1, 2, 3, 6, 9, 12, 18, 24, 36, 48} h.

Reference skill at horizon 0, as the median absolute percentage error:

| | OH_sur | Current method |
|---|---|---|
| CHAMP | 9.2 % | 14.7 % |
| GOCE | 7.4 % | 12.9 % |
| Swarm C POD | 6.5 % | 10.6 % |
| Swarm B POD | 7.6 % | 11.5 % |

### Setup

```python
import mltdm.den_apx as den_apx
den_apx.setup()                       # download, verify (SHA256/md5) and install the model and driver store
den_apx.setup(horizons=[0, 24])       # only some horizons; a later call adds more
den_apx.setup(archive='path/to/apx_model.tar.gz')   # install from a local copy (offline)
den_apx.setup(force=True)             # re-install (the old store is kept as apx_feat.hdf.bak)
den_apx.download_feat()               # only (re)download the driver store
```

The Zenodo record holds two den_apx files: the model archive `apx_model.tar.gz` (about 840 MB, all horizons) and the driver store `apx_feat.hdf` (about 11 MB), which is published separately so that it can be refreshed without re-uploading the models. `setup()` installs the model into `data_dir` (see Local Installation) and downloads the store (md5-checked against the record). If the store cannot be downloaded, an older archive's bundled store is used if there is one; otherwise the store is downloaded, or built from the sources, on first use. `setup()` does nothing if the model and the store are already installed, and downloads only the store if just the store is missing. If the archive is not in the Zenodo record (or Zenodo cannot be reached), `setup()` raises an error telling you to install from a local copy with `setup(archive=...)`. These `mltdm.yaml` keys apply:

* `apx_model`: the archive name on Zenodo.
* `apx_model_dir`: the model folder (default `apx_model`).
* `apx_feat`: the driver store (default `apx_feat.hdf`; also its file name on Zenodo).
* `apx_device`: the XGBoost device, `auto | cuda | cpu`. `auto` uses CUDA when it works. The `device=` argument of `apx_den` overrides it.
* `omni2`, `kyoto_prov`, `kyoto_rt`, `f107_rt`: the driver sources.

### Examples

```python
from mltdm.den_apx import apx_den
m = apx_den(alt=400.)                  # grids as fx_den; models load lazily per horizon

geo  = m.pred_den_geo('2024-05-10 22:00', alt=250.)          # nowcast map (horizon 0)
m.plot_dgeo(geo)                                             # cartopy map
prof = m.pred_den_profile('2024-05-10 22:00', lat=45., lon=-60.)   # 100-700 km, with H_eff
m.plot_profile(prof)
orb  = m.pred_den_orb(spos)            # spos: DataFrame with DateTime, lat, lon, alt (km)
m.plot_dorbit(orb)

# forecast: issued at I, targets up to I + 48 h
fc = m.pred_den(targets, lat=45., lon=-60., alt=400., issue_time=I, prelim=True)
```

Every output is a long DataFrame with these columns: `DateTime`, `lat`, `lon`, `alt`, `den`, `ln_den`, `horizon_h` and `prelim`. Local time in den_apx is the **solar** local time UT + lon/15, not MLT. Times are UTC: naive times are taken as UTC, tz-aware times are converted, and `"now"`/`"today"` mean UTC now/today.

`pred_den_lt` and `plot_dpolar` give polar maps. `pred_den_altlat` and `plot_altlat` give altitude–latitude slices. `pred_den_profile(..., parts=True)` also returns the model terms.

### Drivers and the `prelim` flag

The drivers are hourly Dst and daily F10.7, adjusted to 1 AU. Their features are kept in an HDF store (`data_dir/apx_feat.hdf`), which holds these sources in priority order:

* **OMNI2 hourly** Dst and F10.7. OMNI2 files are streamed and never saved. The store published on Zenodo was built from the OMNI2 files used in training for 1995–2025.
* **Kyoto provisional Dst**, after the last OMNI2 value. It counts as archive data.
* **Kyoto real-time Dst** and **CelesTrak observed F10.7_ADJ** (equal to the OMNI2 F10.7, see `docs/den_apx_f107_check.md`), after the archive data. These are **near-real-time (prelim)** rows.

If the store is missing, it is downloaded from Zenodo on first use, or built from the sources if the download fails (also with `update=False`). The store updates itself when a prediction needs newer drivers (`apx_den(update=False)` turns this off). Updates append new values and replace prelim (or revised) values; they do not rebuild. The driver rows from the earliest changed value on are recomputed, with a 365-day warm-up, and spliced onto the stored rows; earlier rows are left untouched. The result equals a full recompute to within 1e-5. `den_apx.update_feat(full_recompute=True)` recomputes all rows; this also happens automatically when the store format or feature settings change. If an update fails (offline, file in use), a warning is issued and the existing store is used. Updates are throttled per source (OMNI2 and Kyoto provisional every 6 h, CelesTrak every 3 h, Kyoto real-time every update); `den_apx.update_feat(force=True)` fetches everything now. An `apx_den` object caches the driver rows it read: set `m.feat = None` (or make a new object) to reload them after a manual update. `den_apx.update_feat()` updates it explicitly, replacing prelim values with OMNI2/provisional values once those are available. `den_apx.load_feat(sdate, edate)` returns the driver rows and a coverage report. `den_apx.build_feat()` rebuilds the store from scratch. A rebuild uses the current OMNI2 files, which may differ slightly from the files used in training.

Predictions that need prelim drivers raise a `ValueError` unless you pass `prelim=True`. The `prelim` column then flags those rows. `prelim=False` does not mean final: the most recent OMNI2 Dst is quick-look data and can still be revised. Gaps of more than 2 h in the drivers raise an error, or give NaN with `strict=False`. They are never silently filled.

**F10.7 age check:** if the F10.7 value used is more than 72 h old at the issue time:

* rows using prelim drivers raise an error, because the source may have stalled;
* archive rows give a warning only, since OMNI2 has its own gaps.

### Horizons and the lead-time rule

* **Horizon mode** (`horizon=τ`, default 0): every row uses the τ-hour model with the drivers known at t − τ.
* **Forecast mode** (`issue_time=I`): for each target, the lead is L = t − I.
  * The model used is the one with the **smallest trained horizon τ ≥ L**. For example, a 4 h lead uses τ = 6 h. `m.horizon_for(L)` returns it.
  * Drivers are read at t − τ ≤ I, and the code asserts that no driver after I is used.
  * L > 48 h or L < 0 raises a `ValueError`.

### Known limitations

* No in-situ validation below about 250 km or above about 540 km.
* GOCE (about 270 km): OH is about 3–4 % too light. The cause is open (calibration, or a steeper real taper).
* Storm peaks are under-predicted by about 25 %, because the model is driven by Dst only.
* About 8 % of profiles show small (≤ 3 %) dips in the effective scale height near the O/He transition.
* No uncertainty estimate. Skill degrades with horizon (CHAMP about 9 % at 0 h, 13 % at 48 h).
* Near-real-time drivers (Kyoto real-time Dst, recent F10.7) differ from the final values. The skill penalty is not yet quantified, and prelim output is flagged.

### Tests

```
pip install -e .[test]
pytest                    # offline tests; needs_model tests are skipped if the model is not installed
pytest -m network         # tests that access OMNI2/Kyoto/CelesTrak (or set MLTDM_RUN_NETWORK=1)
pytest -m "not slow"      # skip tests that take more than about a minute
```
