# den_apx: F10.7 and Dst consistency check (Phase 3)

Run on 2026-12-03 with `tools/apx_f107_check.py` (local, git-ignored). Plan §6.

## Decision

**Near-real-time F10.7 = CelesTrak `SW-All.csv`, column `F10.7_ADJ`, rows with `F10.7_DATA_TYPE == OBS`.**
`mltdm.yaml`: `f107_rt: https://celestrak.org/SpaceData/SW-All.csv`; reader `mltdm.io.f107_recent`.

OMNI2's F10.7 (word 51) is the flux **adjusted to 1 AU**, not the observed flux. CelesTrak `F10.7_ADJ`
reproduces it exactly on 98 % of days (100 % in 2025), with no day offset and no annual cycle.
`F10.7_OBS` fails the criterion (median |Δ| 2.1 sfu, ±3.5 sfu annual cycle from the Sun–Earth distance).

## Method

- Reference: OMNI2 hourly files `omni2_YYYY.dat` (local copies, `D:/data/OMNI/YEARLY_1HOUR`, the files
  den_pcaxg trained on), parsed by `mltdm.io.omni2_hourly(local_dir=...)`; values ≥ 999.9 are NaN.
  Collapsed to daily as REF `drivers.daily_from_hourly` (first non-NaN value of each date). OMNI2
  repeats one value for all 24 hours of a day (checked: 0 of 3651 days have more than one value).
- Candidate rows: OBS only (INT, PRD and PRM rows excluded). Δ = candidate − OMNI2, matched by date,
  with the candidate shifted by −1, 0, +1 days.
- Annual cycle: least-squares fit Δ = a + b cos ωt + c sin ωt (ω = 2π/365.25 d); amplitude √(b²+c²).
- "exact" = |Δ| < 0.05 sfu.

## Results, 2015-01-01 .. 2024-12-31

| Candidate | offset (d) | N days | median abs Δ | p95 abs Δ | mean Δ | annual amp | exact % |
|---|---|---|---|---|---|---|---|
| CelesTrak F10.7_OBS | −1 | 3644 | 2.40 | 13.88 | +0.011 | 3.585 | 0.9 |
| CelesTrak F10.7_OBS | 0 | 3646 | 2.10 | 5.40 | −0.016 | 3.561 | 1.0 |
| CelesTrak F10.7_OBS | +1 | 3644 | 2.50 | 13.50 | −0.045 | 3.534 | 1.0 |
| CelesTrak F10.7_ADJ | −1 | 3644 | 1.60 | 12.48 | +0.045 | 0.050 | 1.9 |
| **CelesTrak F10.7_ADJ** | **0** | **3646** | **0.00** | **0.00** | **+0.017** | **0.022** | **98.1** |
| CelesTrak F10.7_ADJ | +1 | 3644 | 1.60 | 12.50 | −0.009 | 0.067 | 1.9 |

Units sfu. Offset 0 aligns best: OMNI2 and CelesTrak label the daily value by the same date.

Mean Δ by month of year (offset 0, sfu):

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F10.7_OBS | +3.37 | +2.63 | +1.03 | −0.73 | −2.33 | −3.27 | −3.47 | −2.67 | −1.14 | +0.76 | +2.39 | +3.39 |
| F10.7_ADJ | −0.02 | +0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | +0.08 | +0.09 | −0.01 |

Details for `F10.7_ADJ` (offset 0):

- 69 days differ (2018: 10, 2019: 3, 2020: 2, 2021: 48, 2022: 1, 2023: 4, 2024: 1); median Δ +1.1, range
  −8.5..+11.2 sfu. These look like later revisions of the DRAO values not propagated to the OMNI2 files
  (2021 dominates); they are not systematic.
- 5 OMNI2 days have no CelesTrak OBS row (CelesTrak marks them INT): 2020-10-23, 2020-12-17, 2020-12-18,
  2021-06-16, 2024-08-26. Conversely, where OMNI2 has fill (e.g. 2015-01-13) CelesTrak has INT. Excluding
  INT rows therefore matches OMNI2's gaps closely.
- Other periods (offset 0): 2025 (latest full OMNI2 year): N = 363, median and p95 |Δ| = 0.00, mean 0.000,
  100 % exact (`F10.7_OBS`: median 3.3, annual amp 5.1). 1995–2004: median/p95 0.00/0.00, exact 98.3 %,
  mean +0.55, amp 0.31. 2005–2014: 0.00/0.00, 98.9 %, mean +0.60, amp 0.31. (The non-zero means in the
  early years come from the ~1–2 % of differing days; medians and p95 are 0.)

## Other candidates

- **NOAA SWPC** (`services.swpc.noaa.gov/json/f107_cm_flux.json`, `text/daily-solar-indices.txt`): only the
  last ~30–40 days are served (2026-10-23..2026-12-02 at the time of the check); no overlap with OMNI2
  (local files end 2025-12-31), so it could not be compared with OMNI2. The values are the **observed**
  flux, rounded to 1 sfu. Against CelesTrak over those 41 days, using the 20 UT ("Noon") value: vs
  `F10.7_OBS` median |Δ| 0.30, p95 0.50; vs `F10.7_ADJ` median 2.40, mean +2.22. Not usable without a
  1 AU correction. The yearly archive (`ftp.swpc.noaa.gov/pub/indices/old_indices/YYYY_DSD.txt`) was not
  reachable (FTP 550, HTTPS mirror 404).
- **DRAO Penticton** (`www.spaceweather.gc.ca`): not reachable from this machine (timeout); not tested.

## Kyoto Dst vs OMNI2 Dst (documentary)

- The Kyoto **real-time** server keeps only the current and the previous month (2026-11 and 2026-12 on
  2026-12-03; older months return 403). Earliest available real-time month: **2026-11**. Provisional Dst
  (`dst_provisional/`) currently runs to 2026-10. So no month exists in both the real-time files and
  OMNI2 (or even the provisional files), and the real-time vs final difference **could not be measured**.
  This needs real-time files archived over time (e.g. by the Phase 4 feature store, which keeps prelim rows
  until archive data replace them).
- **Alignment** (same file format, read with `kyoto_dst_rt(base_url=".../dst_provisional/")`), 2025, 8760 h:

  | Kyoto shift (h) | median abs Δ | p95 abs Δ | mean Δ | exact % |
  |---|---|---|---|---|
  | −1 | 2.0 | 10.0 | +0.004 | 11.3 |
  | **0** | **0.0** | **0.0** | **0.000** | **100.0** |
  | +1 | 2.0 | 10.0 | −0.004 | 11.3 |

  Kyoto's first hourly value of a day (column "1", 00–01 UT) equals OMNI2 hour 0 (labelled by the start of
  the hour). `stream_kyoto_dst` labels it 00:00, so its labels already match OMNI2. OMNI2 2025 Dst is
  Kyoto provisional Dst, unchanged.
- Note: in the real-time file created at 17:30 UT on 2026-12-03, the value for 17–18 UT (label 17:00) was
  already present. Real-time values can therefore appear before the end of their hour and may later
  change. The causal rule (Dst labelled H is available at H + 1 h) remains conservative.

## Reachability caveat

All NASA GSFC hosts (`spdf.gsfc.nasa.gov`, CDAWeb) and DRAO timed out from this machine during the check.
OMNI2 was read from local copies of the same SPDF product. `omni2_hourly` streams from SPDF by default and
accepts `local_dir=` for a local mirror. The OMNI2 word positions (Dst = word 41, F10.7 = word 51, 55
words) were checked against DataIO's `data_io.omni.get_1h` column list. They were also checked against
the data: OMNI2 2025 Dst equals Kyoto provisional Dst exactly, and OMNI2 F10.7 equals CelesTrak
`F10.7_ADJ` exactly. `omni2.text` itself could not be fetched.

The 8.12 test (`tests/test_apx_network.py::test_f107_consistency_latest_year`, `-m network`) re-runs the
check on the latest full year. Set `MLTDM_OMNI2_DIR` to read OMNI2 from local files.
