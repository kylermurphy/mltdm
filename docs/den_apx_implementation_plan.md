# Plan: `mltdm.den_apx`, the altitude-PCA-XGBoost density model in mltdm

> **For the user:** put this file in the mltdm repo (e.g. `docs/den_apx_plan.md`) and tell Claude Code:
> *"Read docs/den_apx_plan.md and implement it phase by phase. Stop at the end of each phase, report what passed, and wait for my go-ahead."*
>
> **For Claude Code:** this is the agreed design.
> - The decisions in §2 are final.
> - The rules in §3 are hard constraints.
> - Where this plan and the reference code disagree on a numerical detail, the reference (**REF** = the `den_pcaxg` repository, v0.5.1+) is right; report the disagreement.
> - Ask before changing anything in `den_fx` or in shared modules beyond what §4 lists.

---

## 1. Goal

Add a submodule **`mltdm.den_apx`** that serves the **OH_sur** thermospheric density model from `den_pcaxg`, following the structure and user experience of `mltdm.den_fx`. It provides:

1. **Density at any (time, lat, lon, alt):** 100–700 km, for points, orbits, geographic grids at an altitude, solar-local-time polar grids, vertical profiles and altitude–latitude slices.
2. **Nowcast/historical mode** (horizon 0) and **forecast mode** (issue time + lead time up to 48 h).
3. **A persistent, self-updating driver-feature store** (HDF in `data_dir`), built from OMNI2 hourly data streamed and never stored, plus near-real-time Kyoto Dst and F10.7. Near-real-time rows are replaced by archive data once that is available.
4. **Plotting** in the style of `den_fx`, with no MSIS.
5. **A setup step** that downloads the model archive from Zenodo.

**Model** (ln = natural log, ρ in kg m⁻³, h in km, X = 31 causal features):

```
ln ρ(h, X) = μ(h) + Σ_{k=1..10} â_k(X) v_k(h)            density surrogate (PCA of NRLMSIS 2.1, no MSIS at run time)
           + δ_O(X) · f_O(h, X)                            oxygen-fraction correction (fitted first)
           + δ_H(X) · g(h)                                 heating-mode correction (fitted second), g(484 km) = 1
f_O(h, X) = clip( ν(h) + Σ_{j=1..6} b̂_j(X) w_j(h), 0, 1 )
```

There is one trained model set per horizon τ ∈ {0, 1, 2, 3, 6, 9, 12, 18, 24, 36, 48} h.

**Reference skill** (medAPE, horizon 0):

| | OH_sur | Current method |
|---|---|---|
| CHAMP | 9.2 % | 14.7 % |
| GOCE | 7.4 % | 12.9 % |
| Swarm C POD | 6.5 % | 10.6 % |
| Swarm B POD | 7.6 % | 11.5 % |

## 2. Decisions (agreed with the user)

| # | Decision |
|---|---|
| D1 | Submodule name **`den_apx`** (apx = altitude, PCA, XGBoost) |
| D2 | **Port the prediction path** into mltdm. No runtime dependency on den_pcaxg; den_pcaxg is used only to generate golden test values and the model archive. New runtime dependencies: `xgboost>=3.0`, `tables` (pandas HDF) |
| D3 | Model files hosted on **Zenodo as a new version of the existing mltdm record**, in one archive (`apx_model.tar.gz`) |
| D4 | **Archive drivers:** OMNI2 hourly (Dst and F10.7), as used in training. **Near-real-time:** Kyoto real-time Dst, plus a recent F10.7 source chosen in Phase 3 after a consistency check against OMNI2 |
| D5 | **Feature store** = one HDF file in `data_dir`, built once and then appended to. On every update, check whether near-real-time rows can be replaced by archive data. **OMNI2 is streamed into memory and never written to disk** |
| D6 | **All use cases:** horizon-0 nowcast/historical, forecasts from an issue time, orbit input, geographic maps at an altitude, profiles, altitude–latitude slices |
| D7 | **All plots:** geographic map, polar map in solar local time, profile (+ scale height), altitude–latitude slice, orbit time series. **No MSIS** anywhere in mltdm |
| D8 | **GPU when available, automatic CPU fallback** |
| D9 | **Tests:** fast tests on committed fixtures; downloads in slow/optional tests (`pytest -m network`) |

## 3. Hard rules

1. **Exact equivalence with REF.** For the same features, `den_apx` predictions must match REF's `load_model(...).predict_points` / `predict_profile` to `|Δ ln ρ| < 1e-5` (golden test, §8.1). Feature derivation must match REF's `drivers.build_driver_table` + `features.build_features` to `1e-5` (float32).
2. **Causality.**
   - **Hourly Dst** labelled at the start of hour H is available at H + 1 h.
   - **Daily F10.7** is available at 22:00 UT on its day.
   - **Features for target time t at horizon τ** use the latest driver row with availability ≤ t − τ, and are NaN if that row is older than 2 h (`max_staleness`).
   - **Trailing windows only;** never centred means.
3. **Forecast lead-time mapping.** For issue time I and target t (lead L = t − I), use the **smallest trained horizon τ ≥ L**. Never use τ < L: that would read drivers after the issue time. Error if L > 48 h or L < 0.
4. **Conventions:**
   - UTC, naive `datetime64[ns]`;
   - latitude −90..90;
   - longitude accepted as −180..180 or 0..360, normalised internally;
   - altitude in km, valid 100–700 (raise outside);
   - density returned in kg m⁻³ in column `den`, plus `ln_den`.
5. **Feature names, order and dtype** must match the column lists stored with each XGBoost model (`*.meta.json`).
6. **No MSIS.** `pymsis` must not be imported anywhere in mltdm.
7. **Do not modify `den_fx` behaviour.** Shared helpers may be *added* to `mltdm/io.py` and `mltdm/config.py`. Existing functions keep their signatures.

## 4. Files

```
mltdm/
├── mltdm.yaml                 + den_apx keys (§5.1)
├── config.py                  + den_apx keys in req_keys (missing keys only warn, as now)
├── io.py                      + omni2_hourly() (streamed), + f107_recent() (source chosen in Phase 3)
└── den_apx/
    ├── __init__.py            exports apx_den, setup, load_feat, update_feat; prints a setup hint if files are missing
    ├── setup.py               download, verify and unpack apx_model.tar.gz from Zenodo
    ├── apx_model.py           prediction engine: load horizon folders, evaluate PCA / f_O / corrections; GPU/CPU
    ├── apx_feat.py            driver ingestion, causal feature derivation (port of REF drivers/features), HDF store
    ├── apx_den.py             class apx_den: grids, prediction methods, plotting (mirrors den_fx.fx_den)
    └── _plot.py               (optional) plotting helpers used by apx_den
tools/
├── package_apx.py             run on a machine with den_pcaxg: build apx_model.tar.gz from REF artifacts
└── make_apx_golden.py         run with den_pcaxg installed: write tests/data/apx_golden.npz
tests/
├── conftest.py                markers: network, slow, needs_model; synthetic driver fixtures
├── data/                      apx_golden.npz, omni2_snippet.dat, kyoto_snippet.txt, f107_snippet.*
├── test_apx_feat.py           derivation equivalence, causality, store build/append/replace
├── test_apx_model.py          golden equivalence (needs_model), shapes, GPU fallback
├── test_apx_den.py            API, lead-time mapping, grids, input validation
├── test_apx_plots.py          smoke tests (Agg backend)
└── test_apx_network.py        @network: OMNI2 / Kyoto / F10.7 streaming, setup() download
Notebooks/APX_predict.ipynb    mirrors RF_predict.ipynb
```

Add `pytest` configuration (markers) and an optional `[test]` extra to `pyproject.toml`, and add `xgboost>=3.0` and `tables>=3.9` to the dependencies.

## 5. Specifications

### 5.1 Config (`mltdm.yaml`)

```yaml
apx_model: apx_model.tar.gz            # archive name on Zenodo (same record as den_fx, new version)
apx_model_dir: apx_model               # unpacked under data_dir: apx_model/h00 … h48, VERSION.json
apx_feat: apx_feat.hdf                 # driver-feature store under data_dir
omni2: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/   # omni2_YYYY.dat, streamed only
kyoto_rt: https://wdc.kugi.kyoto-u.ac.jp/dst_realtime/          # monthly real-time Dst
f107_rt: <set in Phase 3>              # near-real-time F10.7 source, after the consistency check
apx_device: auto                       # auto | cuda | cpu
```

Use the existing `config` class. Add the new keys to `req_keys`; as now, missing keys only print a warning.

### 5.2 `io.py` additions

- **`omni2_hourly(sdate, edate, cols=("Dst","F107"))`** → DataFrame `DateTime, Dst, F107` (plus source flags if useful).
  - Stream each `omni2_YYYY.dat` with `requests` into memory (`io.BytesIO`). **Never write it to disk.**
  - Parse the fixed-format words. Dst is word 41 (fill 99999) and F10.7 is word 51 (fill 999.9) in the OMNI2 documentation (`omni2.text`). **Verify these against the documentation and against DataIO's OMNI parser** (`data_io.omni`, which den_pcaxg used for training).
  - Fill values → NaN. Include a progress bar consistent with `io.omni`.
- **Keep `stream_kyoto_dst(url)` as is.** Add a wrapper `kyoto_dst_rt(sdate, edate)` that builds the monthly URLs and returns `DateTime, Dst` with fill values (9999) → NaN.
- **`f107_recent(sdate, edate)`** → daily `Date, F107` from the source chosen in Phase 3 (§6). It must return **observed** (not predicted) values only, flagged by type.

### 5.3 `apx_feat.py`: driver features and the HDF store

**Derivation.** Port REF `drivers.prepare_dst`, `prepare_f107`, `build_driver_table`, `_dst_features`, `_f107_features`, `daily_from_hourly`, and `features.geo_time_features`, `features_at`, `build_features` verbatim (same windows, EWMA definitions, float32). Keep REF's default settings:

| Setting | Value |
|---|---|
| Dst lags | 1, 2, 3, 6, 9, 12, 18, 24, 36, 48 h |
| Dst EWMA half-lives | 3, 12, 24, 48 h |
| Dst minimum window | 24 h |
| F10.7 trailing windows | 27, 54, 81 days |
| F10.7 EWMA half-life | 13 days |
| F10.7 timing | measured 20 UT, latency 2 h |
| Staleness limit | 2 h |
| Dst label | start of the hour |

Each ported function's docstring cites its REF counterpart.

**Store layout** (`data_dir/apx_feat.hdf`, written with `pandas.to_hdf(format="table")` as den_fx does):

| Key | Content |
|---|---|
| `raw_dst` | hourly `DateTime, Dst, src` (`src` ∈ {`omni2`, `kyoto_rt`}) |
| `raw_f107` | daily `Date, F107, src` (`src` ∈ {`omni2`, `<rt source>`}) |
| `drivers` | hourly driver table indexed by availability time `T`, with the 24 REF driver columns (float32), `prelim` (bool: any input in its window is near-real-time) and `src_dst_last`, `src_f107_last` |
| `meta` | build/update time, mltdm version, REF feature settings, coverage, last OMNI2 time for Dst and for F10.7 |

The raw driver series are kept (they are small): appending requires recomputing EWMAs and trailing means with a warm-up. They are derived values, not the OMNI2 files, which are never stored.

**Functions:**
- **`build_feat(sdate="1995-01-01", edate=None)`:** stream OMNI2 years → raw series → for times after the last valid OMNI2 value, fill Dst from Kyoto real-time and F10.7 from the recent source (flag `src`) → build `drivers` → write atomically (to a temp file, then replace).
- **`update_feat(edate=None)`:**
  1. Load the store.
  2. **Replace near-real-time rows:** re-stream OMNI2 for the years spanning the earliest `src != omni2` value, and overwrite any raw value that OMNI2 now provides.
  3. **Extend:** fetch new raw data up to `edate` (default now), from OMNI2 first and near-real-time for the rest.
  4. **Recompute** `drivers` from (earliest changed raw time − 120 days) onward. The warm-up covers the 81-day F10.7 window and the Dst EWMAs.
  5. Splice and write atomically.
  6. Log how many rows were replaced or added.
- **`load_feat(sdate, edate, update=True)`:**
  - read `drivers` rows covering `[sdate − 48 h, edate]` (as a `where` query, like den_fx);
  - if the store is missing, build it (or obtain it from the Zenodo archive if `setup()` provided one);
  - if `edate` is beyond coverage and `update=True`, call `update_feat` first;
  - return the table plus a coverage report.
- **`features_for(times, lat, lon, horizon_h, table)`:** the full 31-column feature matrix (REF `build_features`).
- **`check_coverage(times, horizon_h, table)`:** for any NaN driver row, raise `ValueError` with the missing time range (or warn and return NaN if `strict=False`).

### 5.4 `apx_model.py`: prediction engine

- **`load_horizon(h, device="auto")`** → `ApxHorizon`, cached in a module-level dict, as den_fx caches its models in globals. It reads `data_dir/apx_model/hXX/` (the REF `models/hXX/OH_sur/` layout):
  - `manifest.json`: the shapes in fitting order (oxygen fraction "predicted", then heating mode "static" with `alts`, `values`, `norm_alt = 484`) and metadata;
  - `full_pca.npz`: the density PCA;
  - `full_coef00..09.json` + `.meta.json`: XGBoost models and their column lists;
  - `shape00/`: the oxygen-fraction PCA and its coefficient models;
  - `correction00.json` (δ_O) and `correction01.json` (δ_H), with their `.meta.json`.

  **Read REF's save/load code** (`den_pcaxg.models` `save`/`load_model`/`_load_parts`, `CoefficientModels.save`/`load`, `PredictedShape.save`/`load`, `pca.ProfilePCA.to_npz`/`from_npz`, `pca.CorrectionShape.to_dict`/`from_dict`/`__call__`) for the exact file names, npz keys and interpolation. Reproduce them exactly:
  - **PCA:** evaluated off-grid with `scipy.interpolate.CubicSpline` over the 2-km grid (mean and components);
  - **f_O:** clipped to [0, 1];
  - **Heating mode g(h):** evaluated exactly as `CorrectionShape.__call__`.
- **`ApxHorizon.predict_points(X, alt)`** → ln ρ, shape (n,).
- **`ApxHorizon.predict_profile(X, alts)`** → ln ρ, shape (n, m).
- **`ApxHorizon.parts(X, alts)`** → dict `surrogate`, `f_O`, `delta_O`, `delta_H`, `g` (for diagnostics and plots).
- **XGBoost:** load each model with `xgboost.XGBRegressor().load_model(path)`. Select columns by name from `.meta.json`, in that order, as float32.
- **Device:**
  - `device="auto"`: try `cuda` (`model.set_params(device="cuda")` plus a 1-row test prediction), and on any exception fall back to `cpu` with a one-time message;
  - `cpu` / `cuda` force the device.

  Predictions must be identical within 1e-5 on both devices (test on CPU; on GPU when available).
- **Memory:** predict in chunks (default 200,000 rows) for large grids.

### 5.5 `apx_den.py`: user API (mirrors `fx_den`)

```python
class apx_den:
    HORIZONS = (0, 1, 2, 3, 6, 9, 12, 18, 24, 36, 48)

    def __init__(self, n_lat=30, n_lon=24, n_lt=24, alt=400., alts=None, device="auto"):
        """Grids as in fx_den (geo: lat −89..89 with 2*n_lat points, lon −179..179 with n_lon points;
        polar: n_lat colatitude rings × n_lt solar-local-time sectors), default map altitude `alt`,
        default profile grid `alts` = 100..700 km every 10 km. Models load lazily per horizon."""

    # -- core
    def horizon_for(self, lead_h): ...      # smallest trained τ ≥ lead_h; error if lead_h < 0 or > 48
    def pred_den(self, time, lat, lon, alt, horizon=0, issue_time=None, prelim=False, strict=True) -> pd.DataFrame
        # vectorised points → DateTime, lat, lon, alt, den, ln_den, horizon_h, prelim
        # horizon: drivers at t − horizon (historical / hindcast)
        # issue_time: forecast mode; per row lead = t − issue_time → horizon_for(lead); drivers ≤ issue_time
    def pred_den_orb(self, spos: pd.DataFrame, horizon=0, issue_time=None, prelim=False)   # DateTime, lat, lon, alt
    # -- grids (like fx_den)
    def pred_den_geo(self, sdate, edate=None, alt=None, freq="1h", horizon=0, issue_time=None, prelim=False)
        # long DataFrame: DateTime, lat, lon, alt, den, ln_den, sbslon (from mltdm.subsol), horizon_h
    def pred_den_lt(self, sdate, edate=None, alt=None, hemisphere="North", freq="1h", ...)
        # polar grid in SOLAR local time (lon = 15*(LT − UT_hours)); columns incl. lt, lat
    def pred_den_profile(self, time, lat, lon, alts=None, horizon=0, issue_time=None, prelim=False)
        # DataFrame: DateTime, lat, lon, alt, den, ln_den, H_eff (km, −1/(d ln ρ/dh)), plus parts if parts=True
    def pred_den_altlat(self, time, lon=None, lt=None, lats=None, alts=None, ...)
        # slice at fixed longitude or fixed solar local time
    # -- plots (matplotlib/cartopy; return the mappable like fx_den)
    def plot_dgeo(self, den, ax=None, fig=None, date=None, log=True, **kw)      # coastlines, gridlines, Nightshade,
                                                                              # subsolar longitude line, title with alt + horizon
    def plot_dpolar(self, den, ax=None, fig=None, date=None, theta_offset=-0.5*np.pi, **kw)  # solar LT polar
    def plot_profile(self, prof, ax=None, fig=None, show_heff=True, **kw)    # log-density vs alt (+ H_eff panel)
    def plot_altlat(self, sl, ax=None, fig=None, log=True, **kw)             # pcolormesh alt × lat
    def plot_dorbit(self, orb, ax=None, fig=None, obs_col=None, **kw)        # density time series (+ optional obs)
```

**Behaviour:**
- **Features:** every prediction method calls `apx_feat.load_feat` for the needed time span (plus the 48 h look-back), builds features with `features_for`, and checks coverage. In forecast mode, the drivers must have availability ≤ `issue_time`. Assert this in code, not only by construction.
- **`prelim`:**
  - `prelim=True` allows near-real-time rows and sets the `prelim` column;
  - `prelim=False` (default) raises if any needed driver row is near-real-time. Say in the message that `prelim=True` allows it.
- **Column naming:** `den` in kg m⁻³ plus `alt`. For geo/LT grids, also add a den_fx-compatible alias column, e.g. `f"{alt:g} km den"`, so den_fx-style code keeps working.
- **Input validation:**
  - altitude outside 100–700 km → raise;
  - mixed or tz-aware times → convert to naive UTC, with a warning.

### 5.6 `setup.py` and `__init__.py`

- **`setup(horizons=None, force=False)`:**
  - resolve the Zenodo record (existing `config` logic) and download `apx_model.tar.gz` with `io.dl_file`;
  - verify the checksum (from the archive's `SHA256SUMS`, or Zenodo's md5);
  - extract into `data_dir/apx_model/`, keeping only the requested horizons if `horizons` is given;
  - if the archive contains a prebuilt `apx_feat.hdf`, place it in `data_dir`, then call `update_feat()` to bring it up to date;
  - idempotent; prints `Setup Complete`, like den_fx.
- **`__init__.py`:** as den_fx: import `apx_den`, `setup`, `load_feat`, `update_feat`. If `apx_model/VERSION.json` or `apx_feat.hdf` is missing, print the setup hint.

## 6. The F10.7 consistency check (Phase 3, gates near-real-time use)

The models were trained on **OMNI2 F10.7**. The near-real-time F10.7 must be the **same quantity**: observed vs adjusted-to-1 AU differ by up to ±3.4 % with an annual cycle.

1. **Candidates:**
   - CelesTrak `SW-All.csv` (observed and adjusted columns, observed rows flagged; already used via EUVpy in mltdm);
   - NOAA SWPC daily F10.7;
   - DRAO Penticton flux tables.
2. **Comparison:** over 2015–2024, compare each candidate column with OMNI2 F10.7 (daily). Report the median and 95th percentile of |Δ| and the mean Δ by month of year.
3. **Accept** the column with median |Δ| ≤ 0.5 sfu and no annual cycle. Exclude predicted/forecast rows.
4. **Record** the result in `docs/den_apx_f107_check.md`, set `f107_rt` in `mltdm.yaml`, and add a slow test that re-runs the comparison on a recent year.
5. **If no candidate matches,** stop and ask the user (options: an empirical correction, or "prelim" restricted to Dst only).

Kyoto real-time Dst vs OMNI2 Dst: OMNI2's recent Dst comes from Kyoto. Still, compare over an overlap month and document the typical real-time vs final difference. This doesn't gate anything; it feeds a future real-time penalty study.

## 7. Packaging the model (Phase 1, run where den_pcaxg and its artifacts live)

**`tools/package_apx.py --artifacts <den_pcaxg artifacts root> --out apx_model.tar.gz [--with-feat]`:**
- copy `models/hXX/OH_sur/` → `apx_model/hXX/` for all 11 horizons (fail if any is missing);
- write `apx_model/VERSION.json`:
  - model name `OH_sur`;
  - REF git commit and version;
  - training run date (2026-10-20/22), h0 = 484 km;
  - the horizons and feature settings;
  - the reference skill table (§1);
  - the fitting order `["o_frac", "pc1"]`;
- write `SHA256SUMS`;
- optionally include a prebuilt `apx_feat.hdf`, built by `den_apx.build_feat` through the packaging date (`--with-feat`);
- report the total size. If it exceeds ~1 GB, propose (and test with the golden check) XGBoost's binary `.ubj` format before switching.

**`tools/make_apx_golden.py`** (needs den_pcaxg installed): for a fixed set of 500 points × horizons {0, 6, 24, 48}, write `tests/data/apx_golden.npz`:
- times 2005–2024, all latitudes and longitudes, altitudes 100–700 km;
- the 31-column feature matrix (from REF `build_features`);
- REF's `predict_points`, plus `predict_profile` on 100–700 km every 10 km for 20 of the points;
- REF's driver table for a 30-day window, together with the Dst/F10.7 inputs that produced it.

## 8. Tests and acceptance criteria

| Test | Criterion |
|---|---|
| 8.1 golden model (`needs_model`) | `den_apx` predictions (points and profiles) = REF within 1e-5 at h = 0, 6, 24, 48 |
| 8.2 golden features | ported `build_driver_table` / `build_features` = REF within 1e-5 on the golden window |
| 8.3 causality | features and predictions from drivers truncated at `t − τ` (or at `issue_time`) equal those from the full table |
| 8.4 lead-time mapping | L = 0 → 0; 0.5 → 1; 4 → 6; 6 → 6; 30 → 36; 48 → 48; 49 → error; −1 → error |
| 8.5 store build/append/replace (synthetic, offline) | (a) build; (b) append a later period → identical to a single build over the whole span; (c) mark a period prelim, then supply "archive" values → those rows are replaced, features recomputed with warm-up, result identical to building from the final data |
| 8.6 OMNI2 parser (offline fixture) | Dst/F107 columns, fill → NaN, timestamps |
| 8.7 physics | for 200 states, profiles strictly decreasing, H_eff > 0, f_O ∈ [0, 1] |
| 8.8 API | grid shapes/columns as specified; altitude/time validation; `prelim` behaviour; den_fx-compatible alias column |
| 8.9 plots (Agg) | every plot method runs on a small grid and returns a mappable/axes |
| 8.10 device | CPU always; GPU when available (skip otherwise): CPU = GPU within 1e-5 |
| 8.11 network (`-m network`) | stream one OMNI2 year (nothing left on disk); one Kyoto month; F10.7 recent; `setup()` downloads and verifies the archive |
| 8.12 F10.7 consistency (`-m network`) | §6 criterion on the latest full year |

## 9. Phases (stop after each and report)

1. **P0, reconnaissance.** Read `mltdm` (`config`, `io`, `den_fx`, the notebooks) and the REF modules listed in §5.3–5.4. List the exact file names and npz keys you will read, and any deviation from this plan.
2. **P1, packaging and golden values** (on the den_pcaxg machine): `tools/package_apx.py`, `tools/make_apx_golden.py`, the archive size report. *Done when* the archive and the golden npz exist and the checksum verifies.
3. **P2, prediction engine:** `apx_model.py` + 8.1, 8.7, 8.10. *Done when* the golden test passes on CPU (and GPU if present).
4. **P3, ingestion and the F10.7 check:** `io.omni2_hourly`, `kyoto_dst_rt`, `f107_recent`, the §6 report, 8.6, 8.11, 8.12. *Done when* the F10.7 source is chosen and documented.
5. **P4, feature store:** `apx_feat.py` + 8.2, 8.3, 8.5. *Done when* the store builds from 1995 to now, appends, and replaces prelim rows.
6. **P5, API:** `apx_den` prediction methods + 8.4, 8.8.
7. **P6, plots:** plot methods + 8.9.
8. **P7, setup, init and config:** `setup.py`, `__init__.py`, `mltdm.yaml`, `config.req_keys`, `pyproject.toml`.
9. **P8, notebook and docs:**
   - `Notebooks/APX_predict.ipynb`, mirroring `RF_predict.ipynb`: setup, geo map at 400 and 250 km, polar LT, profile with H_eff, altitude–latitude slice, orbit, and a forecast example with an issue time and `prelim=True`;
   - a README section covering what den_apx is, setup, examples, drivers and prelim, the lead-time rule, and the limitations.

## 10. Pitfalls to watch

- **Lead-time mapping:** smallest τ ≥ lead (rule 3). Getting this wrong silently uses future data.
- **Warm-up when appending:** EWMAs and 81-day trailing means need history. Always recompute from ≥ 120 days before the first changed raw value; test 8.5 checks this.
- **F10.7 timing:** the daily value becomes available at 22 UT. A forecast issued at 12 UT uses the *previous* day's F10.7.
- **Dst labelling:** OMNI2 and Kyoto label the hour by its start; the value is available one hour later.
- **Staleness:** gaps longer than 2 h produce NaN features → coverage error (or NaN output with `strict=False`), never silent filling.
- **den_fx's `io.omni` reads 5-min data from the high-resolution OMNI directory.** OMNI2 hourly is a different product, under `low_res_omni`.
- **HDF:** keep `format="table"` with `data_columns` for `where` queries. Write atomically, so an interrupted update cannot corrupt the store.
- **Longitude and local time:**
  - OH_sur uses **solar** local time = UT + lon/15 (mean solar time), not MLT;
  - `pred_den_lt` converts the LT grid to longitude per time step;
  - use `mltdm.subsol` only for the subsolar line in plots.

## 11. Known limitations (state them in the README)

- **No in-situ validation below ≈ 250 km or above ≈ 540 km.**
- **GOCE (≈ 270 km):** OH is ≈ 3–4 % too light (calibration, or a steeper real taper; open).
- **Storm peaks** are under-predicted by ≈ 25 % (Dst-only driving).
- **About 8 % of profiles** show small (≤ 3 %) dips in effective scale height near the O/He transition.
- **No uncertainty estimate.** Skill degrades with horizon (CHAMP ≈ 9 % at 0 h → 13 % at 48 h).
- **Near-real-time drivers** (Kyoto real-time Dst, recent F10.7) differ from final values. The skill penalty is not yet quantified; prelim output is flagged.

## 12. Implementation notes (as built)

Deviations from, and additions to, the plan above:

- **Splice-based driver recompute.** `update_feat` finds the availability time T_c of the earliest added/replaced/revised/removed raw value (Dst label + 1 h, F10.7 date + 22 h). It recomputes the drivers from the raw data starting `WARMUP` = 365 days before T_c (not 120 days as in section 5.3 step 4: the 13-day F10.7 EWMA needs ~220 days to agree to 1e-5) and splices the rows with T ≥ T_c onto the stored rows with T < T_c, which stay bit for bit. `prelim` for the spliced rows follows the whole-series rule. A full recompute is done when there are no stored drivers, when the columns (migration) or the meta settings differ, or with `update_feat(full_recompute=True)`; `build_feat` always computes fully. If no raw value changed, only `meta` is rewritten (copy + atomic replace). On the real store, splice equals a full recompute bit for bit; on synthetic tests it differs by at most 1 float32 ulp (7.6e-6) in a few F10.7 EWMA values.
- **Source chain and `src` values.** Dst: `omni2` → `kyoto_prov` (Kyoto provisional, archive quality) → `kyoto_rt` (Kyoto real-time); F10.7: `omni2` → `celestrak`. Each source fills only the times after the last valid value of the sources above it.
- **`prelim` definition.** A driver row is prelim if T ≥ the availability time of the earliest near-real-time (`kyoto_rt`, `celestrak`) raw value; EWMAs carry information forward, so every later row is flagged. `prelim=False` is not "final": recent OMNI2 Dst is quick-look and can be revised (updates pick revisions up).
- **F10.7 source.** CelesTrak `F10.7_ADJ` (observed rows); OMNI2's F10.7 is the flux adjusted to 1 AU and equals it (`docs/den_apx_f107_check.md`).
- **F10.7 age check.** Rows carry `f107_T`; if the F10.7 used is more than 72 h old at the issue time, prelim rows raise (stalled source) and archive rows warn (OMNI2 has its own gaps).
- **Store as a separate Zenodo file.** The driver store (built from the training-era OMNI2 files for 1995–2025, then extended) is published as `apx_feat.hdf` next to `apx_model.tar.gz` in the same Zenodo record; the archive no longer carries it (`tools/package_apx.py` includes it only with `--feat`, and exports the release copy with `--export-feat`). `download_feat()` fetches it (md5 from the Zenodo API, validity check, atomic placement under the store lock; a 404 gives a FileNotFoundError). `load_feat` downloads a missing store and builds it only if that fails; `setup()` downloads it (with `force=True` the old one is kept as `.bak`), falls back to an older archive's bundled store, and downloads only the store when the models are complete.
- **Model format.** XGBoost models are stored as `.ubj` (UBJSON); requires xgboost ≥ 3.4 (saved with 3.4.2).
- **Store robustness.** Lock file `<store>.lock` (stale after 30 min), atomic replace with retries (Windows), cleanup of stale temp files, a clear error for an unreadable store; a failed update warns and the existing store is used. Per-source throttles in `update_feat` (OMNI2 6 h, retried 1 h after a failure; Kyoto provisional 6 h; CelesTrak 3 h; Kyoto real-time every update; `force=True` bypasses), `load_feat` updates at most every 10 min. An OMNI2 failure during an update is tolerated (meta `omni2_ok` False; near-real-time sources fill in).
- **`tools/` is local-only** (packaging, golden-value and check scripts; git-ignored, not part of the package).
