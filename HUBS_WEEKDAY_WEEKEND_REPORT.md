# Four-hub ingestion and weekday/weekend NO₂ test (2021–2025)

Run `data/runs/hubs_2021_2025_20261206/` · scripts `scripts/hubs_2021_2025/` · 2026-12-06.
Only new files were added; existing data, the archive and `src/` were not modified.

## 1. What was ingested

The 2021–2025 study area (17.5–23.0 E, 58.7–61.0 N) cut off Stockholm's surroundings 32 km to
the west and Turku's 43 km to the east. The new grid covers at least 120 km around every hub.

| Item | Detail |
|---|---|
| Grid | 3,168 cells of 0.1°, centroids 15.85–24.55 E, 58.15–61.65 N. All 504 earlier cells are included with identical ids. |
| Hubs | Stockholm (59.3293, 18.0686), Turku (60.435, 22.225), Naantali (60.467, 22.033), Mariehamn (60.097, 19.934). Each has 713–741 cells within 120 km. |
| Weekly NO₂ | The existing unmodified extractor (S5P NRTI L3, 261 weeks). Coverage in 2023 is 82.1%. **Identical to the earlier run on the 504 shared cells:** 2021, 2023 and 2025 each have r = 1.00000 and a median difference of 0. |
| Daily NO₂ | New: 1,826 days × 3,168 cells, NRTI and OFFL, using the same cell boxes (±0.1°) and scale (3,500 m). NRTI has data on 1,652 days and OFFL on 1,668. Zero failed days. |
| Wind | ERA5-Land 10 m u/v at 11:00 UTC at each hub point, 1,826 days × 4 hubs, no gaps. |
| Vessel density | EMODnet 2021–2024, as before. 2021 comes via the WMS centroid fallback because WCS can't serve it. The WMS-vs-WCS check for 2023 gives r = 0.69 (0.73 in the earlier run). 2025 is not published. |

**Quality and processing notes**
- **QA:** the GEE catalog states its S5P L3 NO₂ is already filtered at QA ≥ 75%. This matches
  Pseftogkas 2021, Latsch 2025 and Fioletov 2025.
- **NRTI vs OFFL:** across 3.08 M cell-days with both products, r = 0.907 and NRTI is lower by
  2.50 µmol m⁻² on average. All results below are given for both.
- **Earth Engine quota:** the project is in GEE noncommercial **restricted mode** (quota
  exceeded). Jobs completed but were throttled (HTTP 429s retried).

## 2. Weekday/weekend test

**Idea (Fioletov et al. 2025):** urban NOx emissions on Sundays are 20–50% below workday
levels. Road traffic and commuting drop on Sundays; scheduled ferry traffic is assumed not to.
That assumption is not verified, because EMODnet is monthly and daily AIS would be needed.

**Setup**
- For each hub and day: *enhancement* = mean NO₂ within 15 km of the hub − mean NO₂ in a
  background ring.
  - Primary ring is 60–120 km; the 40–80 km ring is a sensitivity check.
  - Ring cells within 30 km of another hub are excluded.
- A day counts only if ≥ 50% of near cells and of ring cells have data.
- Day types use national holidays (SE for Stockholm, FI for the others), plus Midsummer Eve,
  24 December and 31 December.

**Statistics**
- Bootstrap over ISO weeks, 2,000 resamples.
- OLS with month and year fixed effects plus wind speed, with Newey–West HAC standard errors.
- Hub comparisons use a paired-week bootstrap.

### 2.1 Sunday change in the hub enhancement

Primary setting: NRTI, April–September, 60–120 km ring.

| Hub | Workday enhancement (µmol m⁻²) | Sunday enhancement | Sunday change (HAC regression) | Weekend effect [95% CI] |
|---|---|---|---|---|
| Stockholm | 5.72 | 3.93 | −1.43 ± 0.43, p = 0.001 | 31% [13, 47] |
| Turku | 3.20 | 1.45 | −1.89 ± 0.66, p = 0.004 | 55% [15, 93] |
| Naantali | 2.14 | 0.45 | −1.80 ± 0.57, p = 0.002 | 79% [30, 123] |
| Mariehamn | **−1.13** (no enhancement) | −0.81 | +0.34 ± 0.37, p = 0.35 | not meaningful (denominator ≈ 0) |

**Background check:** near-hub NO₂ on Sundays relative to workdays is 0.84–0.89 at the three
cities. The background rings fall less (0.91–0.97), so the drop is local, not regional. At
Mariehamn, near (0.94) and ring (0.92) fall by the same amount.

### 2.2 Hub-to-hub differences in the Sunday change

Paired-week bootstrap on the absolute change, in µmol m⁻². Compared with Mariehamn, every city
shows a larger Sunday drop. This holds in **all 16 settings** (2 products × 2 rings × 2
seasons, each hub vs Mariehamn).

| Comparison (NRTI, Apr–Sep, 60–120 km) | Difference | 95% CI | p |
|---|---|---|---|
| Stockholm − Mariehamn | −2.10 | [−3.37, −0.76] | 0.004 |
| Turku − Mariehamn | −2.02 | [−3.54, −0.58] | 0.010 |
| Naantali − Mariehamn | −2.00 | [−3.34, −0.76] | 0.002 |
| Stockholm − Turku | −0.10 | [−1.68, 1.54] | 0.92 |

**Ranges across all 16 settings**
- City vs Mariehamn: p = 0.000–0.018.
- Stockholm vs Turku: never significant on the absolute scale (p = 0.20–0.92).

### 2.3 Sensitivity

| Check | Outcome |
|---|---|
| OFFL instead of NRTI | Same pattern. Stockholm 24% [6, 40]; Turku 73% [32, 111]; Naantali 95% [34, 151]; Mariehamn's Sunday change +0.14, p = 0.68. |
| Full year instead of Apr–Sep | Larger Sunday drops at the cities (−2.4 to −2.8 µmol m⁻², all p ≤ 0.0002). Mariehamn: p = 0.66. |
| 40–80 km ring | Same pattern (§2.2). |
| Wind < 5 m s⁻¹ days only | Same pattern. Stockholm 30%, Turku 50%, Naantali 68%, all with CIs above 0. Only 31–41 Sundays remain at Mariehamn. |
| Saturdays | Smaller drops than Sundays at the cities. Stockholm −0.90 (p = 0.04); Turku −1.67 (p = 0.02). This is consistent with a traffic-type weekly cycle. |
| Holidays | Stockholm −2.9 (p = 0.03); Turku and Naantali not significant. Mariehamn **+1.3 (p = 0.01)**: NO₂ near Mariehamn is *higher* on holidays. This is unexplained and based on few days (Midsummer, Christmas). Check before interpreting. |

## 3. Interpretation

1. **The enhancement at all three city hubs has a strong weekly cycle.**
   - About 30% of Stockholm's enhancement and about 55–80% of Turku's and Naantali's
     disappears on Sundays. This is within or above the 20–50% urban range in Fioletov
     et al. (2025).
   - Sources that keep a constant 7-day schedule, such as scheduled ferries, can't produce
     this part of the signal.
2. **What remains on Sundays is an upper bound on non-weekly sources** (ferries, continuous
   industry, carry-over from Saturday): about 3.9 µmol m⁻² at Stockholm, 1.4 at Turku and 0.4
   at Naantali. Turku's and Naantali's enhancement is therefore mostly weekday-driven.
3. **Mariehamn has no enhancement on any day type and no weekly cycle.** With a small town and
   a major ferry stop, this matches the earlier finding: the ferry signal is not detectable by
   TROPOMI at this scale.
4. **Limits on attribution**
   - A Sunday drop doesn't mean "road traffic only". Port **cargo handling, port-related
     trucking and industry** also follow a working-week cycle, so they would also drop.
   - The test separates *weekly-cycling* from *constant* sources, not city from port as such.
   - Separating cargo-port activity from road traffic would need daily AIS by vessel type,
     or a city with similar population but no port.
5. **Stockholm vs Turku:** their absolute Sunday drops are the same (about 1.8 µmol m⁻²). The
   percentage differs only because Turku's workday enhancement is smaller.

## 4. Outputs

`data/runs/hubs_2021_2025_20261206/`:

| Path | Contents |
|---|---|
| `inputs/grid_cells.csv` | Extended grid with distances to each hub |
| `inputs/panel_{year}.parquet` | Weekly panels |
| `aux/no2/{year}.parquet` | Weekly NO₂ (existing extractor) |
| `aux/no2_daily/{year}.parquet` | Daily NRTI and OFFL NO₂ with pixel counts and OFFL cloud fraction |
| `aux/era5_hub_wind/hub_wind_daily.parquet` | Daily hub wind |
| `aux/vessel_density/` | EMODnet 2021–2024 on the extended grid |
| `analysis/weekday_weekend/WW1_hub_weekend_effects.csv` | Every hub × product × ring × season × wind setting |
| `analysis/weekday_weekend/WW2_hac_regressions.csv` | HAC regression coefficients |
| `analysis/weekday_weekend/WW3_hub_differences.csv` | Hub differences, ratio and absolute |
| `analysis/weekday_weekend/hub_daily_series.parquet` | Daily hub series |
| `analysis/weekday_weekend/cell_sunday_ratio_AprSep_nrti.csv` | Cell-level map of Sunday/workday ratios |

## 5. Reproduce

```bash
R=data/runs/hubs_2021_2025_20261206
.venv/bin/python scripts/hubs_2021_2025/build_panel_extended.py --run-dir $R
for y in 2021 2022 2023 2024 2025; do
  .venv/bin/python scripts/ingest_2021_2025/run_job.py --source no2 --year $y --run-dir $R
  .venv/bin/python scripts/hubs_2021_2025/extract_no2_daily.py --run-dir $R --year $y
done
.venv/bin/python scripts/hubs_2021_2025/extract_era5_hub_wind.py --run-dir $R
.venv/bin/python scripts/hubs_2021_2025/fetch_vessel_density_extended.py --run-dir $R
.venv/bin/python scripts/hubs_2021_2025/weekday_weekend.py --run-dir $R   # needs: pip install holidays==0.110
```

Literature context: `docs/literature/RELATED_WORK_NOTES.md`.
