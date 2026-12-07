# Four-hub NO₂: wind, season and land-fraction checks, full re-run and model audit

Run `data/runs/hubs_2021_2025_20261206/` · 2026-12-07. Only new files were added; existing outputs are unchanged.

New scripts in `scripts/hubs_2021_2025/`:

| Script | Purpose |
|---|---|
| `extract_landcover.py` | ESA WorldCover 2021 land, built-up, cropland and tree fractions per cell (Earth Engine) |
| `extra_checks.py` | Wind, season, land/built-up controls, untransformed scale |
| `model_checks.py` | Implementation checks, null simulations, weekly placebo |
| `calibrated_tests.py` | Simulation-calibrated p-values for the cross-sectional tests |

Outputs are in `analysis/extra_checks/`, `analysis/model_checks/` and `aux/landcover/`.

## Summary

1. **The whole analysis reproduces exactly.** Every analysis step of both runs (504-cell and four-hub) was re-run from the stored
   extracted data in a copy of each run folder. All 45 output tables and metadata files are byte-identical to the committed versions.
2. **The block-clustered p-values for the cross-sectional (map-based) tests are too optimistic.** NO₂ varies smoothly in space,
   with a correlation length of about 32 km. In simulated fields with that structure and no hub effect, the distance-decay and
   level tests reject at p < 0.05 in 25–74% of cases, not 5%. The wild bootstrap doesn't fix this.

   After calibrating against those simulations:
   - Stockholm's gradient and the city-vs-Mariehamn level differences remain significant.
   - **The Turku distance gradient and the vessel-density association do not.**
3. **The tests that use variation over time are sound:**
   - the wind test (new);
   - the weekday/weekend test;
   - the within-cell monthly vessel test.

   A placebo, alternative standard errors and both seasons all confirm them.
4. **The wind test is strong evidence of a local source at each city:**
   - Downwind of Stockholm, Turku and Naantali, NO₂ is 3.5–4.7 µmol m⁻² higher than in the same sectors when they are upwind
     (April–September).
   - That's above every one of 86 placebo points with no hub.
   - Mariehamn shows no downwind excess.
5. **Season:** October–March shows the same pattern, stronger: larger city enhancements, a larger Sunday drop, and still nothing
   at Mariehamn.
6. **Land and built-up fraction:**
   - After controlling for them, Turku's and Naantali's near-hub excess disappears (+6%, p = 0.39), while Stockholm keeps +31%.
   - The city-vs-Mariehamn level difference survives (+32–34%).
   - The vessel-density association disappears (+0.4%, p = 0.30).

**Overall:** the paper should rest on the wind and weekly-cycle tests, which separate source types, and on calibrated
cross-sectional results. It should not use the block-clustered gradient p-values.

---

## 1. Full re-run

- **Steps run:**
  - 504-cell run: `build_panel`, `build_sea_geoms`, `compare_results`, `robust_stats`, `block_size_sensitivity`,
    `trend_year_shock_check`.
  - Four-hub run: `build_panel_extended`, `weekday_weekend`, `robust_hubs`, `make_paper_figures`.
- **How:** each run folder was copied to a scratch location and the steps ran there. The total time was 3.6 minutes.
- **Result:** 45 of 45 outputs (CSV, Parquet, JSON) are byte-identical, so nothing depends on undocumented state.
- **Not re-run:** the Earth Engine extractions (NO₂ weekly and daily, Sentinel-1/2, ERA5) and the EMODnet download. They take
  many hours in Earth Engine's restricted mode, and the stored extractions are the inputs. The extraction code itself was
  validated when it was first run: weekly NO₂ on the 504 shared cells matched the earlier run with r = 1.00000.

## 2. Model audit

### M1–M2: implementation

| Check | Result |
|---|---|
| Own cluster-robust SE (used by the wild bootstrap) vs statsmodels CR1 | Identical; relative difference 1.5 × 10⁻¹² |
| H5 two-way fixed-effects within transformation (alternating projections) vs explicit cell + year-month dummies | Identical coefficient; difference 5 × 10⁻¹⁴ (n = 38,574) |

### M3: are the cross-sectional p-values calibrated? No.

**Setup**
- Residual spatial correlation (2023, after region + distance) falls from 0.81 at 5 km to 0.13 at 65 km and about 0 at 105 km.
  An exponential fit gives a correlation length of **L = 32 km**.
- 300 Gaussian random fields with that correlation were simulated on the real cells, with a persistent part and a yearly part
  and the real missing-data pattern. They contain **no hub effect**.

**Share of simulations with p < 0.05 (target 5%)**

| Test | Naive OLS | Cluster 0.5° × 0.25° | Cluster 1° × 0.5° | Cluster 2° × 1° | Wild bootstrap, 0.5° / 1° / 2° |
|---|---|---|---|---|---|
| H1 decay, Stockholm | 87% | 48% | 31% | 25% | 45% / 26% / 15% |
| H1 decay, Turku | 90% | 46% | 31% | 28% | 44% / 25% / 14% |
| H2 level, Stockholm vs Turku | 88% | 52% | 45% | 37% | 48% / 41% / 20% |
| H3 near vs ring, Turku | 78% | 74% | 64% | 62% | **0% / 0% / 0%** |
| H4 vessel density + distance | 62% | 20% | 13% | 9% | 17% / 9% / 5% |

**Why**
- A smooth field contains chance gradients and level differences at the 50–200 km scale of these tests.
- Correlation reaches across block boundaries, so blocks aren't independent.
- H3 has only 1–2 blocks near each hub:
  - the cluster SE breaks down;
  - the wild bootstrap is degenerate and never rejects.

  This is the known failure with very few "treated" clusters (MacKinnon & Webb 2017).

### M5: simulation-calibrated p-values

**Method**
- The observed block-clustered t-statistic is compared with its distribution over 2,000 null simulations, for each test.
- A smoother null (1.5 L) is the sensitivity check.
- File: `M5_calibrated_pvalues.csv`.

| Test | Estimate | p (cluster, reported before) | **p calibrated** (L / 1.5 L) |
|---|---|---|---|
| H1 Stockholm 0–120 km | −2.7%/10 km | < 0.0001 | **0.0005 / 0.003** |
| H1 Stockholm west / east | −3.0 / −2.4% | < 0.001 | **0.001 / 0.007 (west); 0.005 / 0.013 (east)** |
| H1 Turku 0–60 km | −3.3% | 0.004 | 0.13 / 0.14 |
| H1 Turku west | −1.9% | < 0.001 | 0.10 / 0.12 |
| H1 Naantali west | −1.6% | < 0.001 | 0.11 / 0.13 |
| H1 Mariehamn east | +1.0% | 0.002 | 0.13 / 0.17 |
| H3 Stockholm near vs ring | ×1.41 | < 0.0001 | **0.0005 / 0.0005** |
| H3 Turku / Naantali / Mariehamn | ×1.18 / 1.10 / 0.94 | < 0.02 | 0.18 / 0.52 / 0.42 |
| H2 level, Stockholm vs Mariehamn | ×1.36 | < 0.0001 | **0.014 / 0.024** |
| H2 level, Turku vs Mariehamn | ×1.39 | < 0.0001 | **0.041** / 0.089 |
| H2 level, Stockholm vs Turku | ×0.98 | 0.71 | 0.91 / 0.93 |
| H2 slope, Stockholm − Mariehamn | −2.1 pp | < 0.0001 | 0.041 / 0.058 |
| H2 slope, Stockholm − Turku | −3.5 pp | < 0.0001 | 0.036 / 0.059 |
| H4 vessel density (region + year FE) | +3.0% | < 0.0001 | **0.011 / 0.021** |
| H4 vessel density + distance | +1.9% | 0.0009 | 0.057 / 0.076 |

**How conservative is this?** L was estimated from residuals that still contain some unmodelled hub structure, which slightly
overstates the background correlation. Real effects can therefore be a little stronger than these p-values suggest.

### M4: the weekly-cycle test is calibrated

**Standard errors:** the Sunday effect gets nearly the same p-value from all three methods:
- HAC (7 lags over valid days);
- SEs clustered by ISO week;
- SEs clustered by month.

For example, Stockholm (April–September) gives p = 0.0024 / 0.0051 / 0.0020.

**Placebo:** each weekday in turn was labelled "Sunday".
- At all three cities, Sunday is the most negative day.
- Mondays are significantly *high* at Turku and Naantali (+1.4 to +1.5 µmol m⁻², p ≈ 0.001).
- Single weekdays at Mariehamn reach p ≈ 0.03–0.04 (Mon −0.7, Fri +0.9). That's about what chance produces across 28 tests.

File: `M4_weekly_placebo_and_se.csv`.

## 3. Wind check (C1)

**Method**
- The 10–60 km annulus around each hub is split into 8 sectors of 45°.
- Each day, each sector's NO₂ is taken relative to the same day's 60–120 km ring.
- The sector's value when it lies downwind of the hub (ERA5-Land wind at 11 UTC, ±22.5°) is compared with the *same sector*
  when it lies upwind. This cancels fixed geography such as land vs sea or mainland vs archipelago.
- Days with wind < 2 m/s are dropped. CIs come from a week-block bootstrap.

**Downwind minus upwind, µmol m⁻²**

| Hub | Apr–Sep [95% CI] | Oct–Mar | All year |
|---|---|---|---|
| Stockholm | **+4.7 [4.1, 5.3]** | +12.1 [7.3, 18.9] | +5.7 |
| Turku | **+3.6 [2.9, 4.2]** | +4.3 [0.8, 7.3] | +3.7 |
| Naantali | **+3.5 [2.8, 4.2]** | +4.7 [−0.3, 8.2] | +3.6 |
| Mariehamn | −0.8 [−1.3, −0.4] | −0.5 [−1.5, 0.3] | −0.8 |

**Placebo**
- The same statistic was computed at 86 background points at least 60 km from every hub, with hub cells excluded.
- It gives a mean of −0.18 µmol m⁻² (95% of points between −1.4 and +1.7, maximum +2.4).
- **Every city value is above every placebo point.** Mariehamn's −0.8 is typical of a location with no source; open-sea
  points in the north are often negative.

**Interpretation**
- NO₂ around each city moves with the wind, the signature of an emission source at the hub.
- Combined with the weekly cycle, this places a working-week source at each city.
- Nothing comparable is detectable at the ferry hub.

File for a downwind/upwind distance-profile figure: `C1_wind_distance_profile_AprSep.csv`.

## 4. Season check (C2)

**Coverage:** in October–March, 69% of cell-weeks have a value, against 99.9% in April–September. Of those, 17.8% are ≤ 0
and dropped by the log (1.3% in summer), so winter is also shown on the untransformed scale.

| Test | Apr–Sep | Oct–Mar |
|---|---|---|
| Sunday change in enhancement, Stockholm | −1.44 µmol m⁻² (p = 0.001) | −3.97 (p = 0.003) |
| Sunday change, Turku | −1.90 (p = 0.004) | −4.35 (p = 0.04) |
| Sunday change, Naantali | −1.79 (p = 0.002) | −2.22 (p = 0.11) |
| Sunday change, Mariehamn | +0.33 (p = 0.37) | −0.45 (p = 0.40) |
| Workday enhancement, Stockholm / Turku / Naantali / Mariehamn | 5.7 / 3.2 / 2.1 / −1.1 | 10.0 / 9.7 / 7.4 / −0.7 |
| H1 decay, Stockholm (log) | −2.7%/10 km | −3.1%/10 km |
| H1 decay, Turku 0–60 km (log) | −3.3% | −5.0% |
| Near ÷ ring (log): Stockholm / Turku / Naantali / Mariehamn | 1.41 / 1.18 / 1.10 / 0.94 | 1.46 / 1.29 / 1.22 / 1.00 |
| Level vs Mariehamn within 30 km: Stockholm / Turku | +36% / +39% | +39% / +39% |

- City enhancements roughly double or triple in winter. This is consistent with heating plus a longer NO₂ lifetime.
- On the untransformed scale, Mariehamn shows a small winter near-hub excess (+8.5%, cluster p < 0.001, but wild p = 0.22 and
  only 1 near block), the town's heating season showing faintly. Mariehamn still has no weekly cycle in winter.

## 5. Land and built-up fraction (C3)

**Data:** ESA WorldCover 2021 (10 m), averaged over each cell's NO₂ box (±0.1°). Open sea, which WorldCover leaves without data,
is counted as water.

**Near-hub cells (≤ 15 km)**

| Hub | Land | Built-up |
|---|---|---|
| Stockholm | 83% | 16.5% |
| Turku | 80% | 8.0% |
| Naantali | 72% | 4.5% |
| Mariehamn | 48% | 1.0% |

**April–September (log), adding land and built-up fraction as covariates**

| Test | Without controls | With controls |
|---|---|---|
| H3 near vs ring, Stockholm | +41% | **+31%** (cluster p < 0.0001, wild 0.006) |
| H3 Turku | +18% | +6% (p = 0.39) |
| H3 Naantali | +10% | +1% (p = 0.85) |
| H3 Mariehamn | −6% | −9% |
| H1 Stockholm 0–120 km | −2.7%/10 km | −2.6%/10 km |
| H1 Turku 0–60 km | −3.3% | −1.9% (p = 0.03 / wild 0.06) |
| Level vs Mariehamn, Stockholm / Turku | +36% / +39% | **+34% / +32%** |
| Level, Stockholm vs Turku | −2% | −6% (p = 0.10) |
| H4 NO₂ ~ vessel density + distance | +0.9% (p = 0.07) | **+0.4% (p = 0.30)** |

**Interpretation**
- Turku's and Naantali's near-hub excess is fully accounted for by how much land and built-up area surrounds them. Their NO₂ sits
  where the urban land is, which fits a city-type source. Partly it may also reflect the lower retrieval values over sea
  compared with land.
- Stockholm has an excess beyond its immediate built-up fraction, as expected for a metropolitan area whose traffic and plume
  extend beyond the 0.1° box.
- The cross-sectional vessel-density association disappears once land and built-up area are controlled.
- Controlling for built-up area partly controls for the city source itself, so these models answer "is there an excess *beyond*
  local urban land?", not "is there a city effect?".

## 6. Untransformed-scale check (C4)

- In April–September the log drops only 1.3% of weekly values (those ≤ 0).
- Refitting on µmol m⁻² gives the same results:
  - Stockholm: −2.9%/10 km, near ÷ ring +41%.
  - Turku: 0–60 km −2.8%, west −1.7%.
  - Levels vs Mariehamn: +33% and +39%.
- The log transform is not driving the results.

## 7. What this means for the paper

1. **Primary evidence (temporal, well calibrated):**
   - the weekly cycle: a Sunday drop at all three cities in both seasons, none at Mariehamn;
   - the wind test: a downwind excess at all three cities, above every placebo point, none at Mariehamn.

   Together they show a working-week, hub-centred source at the cities and none detectable at the ferry hub.
2. **Cross-sectional results:**
   - Report them with **simulation-calibrated p-values** (Section 2, M5), not the block-clustered or wild-bootstrap ones.
   - Stockholm's gradient and the city-vs-Mariehamn levels survive calibration.
   - The Turku gradient and the near-vs-ring contrasts at Turku, Naantali and Mariehamn should be described, not tested.
3. **Vessel density:** there is no robust association.
   - The cross-sectional link falls to p ≈ 0.06–0.08 when calibrated with distance controlled, and to p = 0.30 with land and
     built-up fraction added.
   - The within-cell monthly test is null (p = 0.13).
4. **Methods contribution:** this simulation can be part of the paper. It shows that standard cluster-robust inference
   overstates significance for satellite NO₂ gradients, which is useful to readers.
5. **Changes to the earlier reports:**
   - In `HUBS_ROBUST_TESTS_REPORT.md`, the H1–H4 p-values are too small. Use Section 2 here instead.
   - The H3 "wild p" values there are not valid: the wild bootstrap never rejects with 1–2 near blocks.
   - The weekday/weekend results and conclusions stand.

## Reproduce

```bash
R=data/runs/hubs_2021_2025_20261206
.venv/bin/python scripts/hubs_2021_2025/extract_landcover.py --run-dir $R      # Earth Engine, ~25 min in restricted mode
.venv/bin/python scripts/hubs_2021_2025/extra_checks.py --run-dir $R           # ~2 min
.venv/bin/python scripts/hubs_2021_2025/model_checks.py --run-dir $R --nsim 300 --wild-reps 199   # ~4 min
.venv/bin/python scripts/hubs_2021_2025/calibrated_tests.py --run-dir $R --nsim 2000             # ~1 min
```
