# How much ship NO₂ does the wind carry onto the coast and the port cities?

Run `data/runs/hubs_2021_2025_20261206/` · 2026-12-08. Only new files were added.

- **Script:** `scripts/hubs_2021_2025/ship_transport.py`
- **Outputs:** `analysis/ship_transport/`
  - T1 coefficients
  - T2 hub contributions
  - T3 permutation null
  - T4 ship NO₂ per cell
  - meta
- **Figure:** `figures/fig9_ship_no2_on_the_coast`

## Method

**Upwind exposure.** For every grid cell (1,715 cells within 120 km of a hub) and every day, the script computes how
much **ship traffic** and how much **land NOx** lie upwind.
- **Ship traffic:** EMODnet vessel density, mean 2021–2024.
- **Land NOx:** EDGAR v8.1 2022 total minus shipping, covering cities, roads and power plants.
- **Weighting:** each source is weighted by its angle from straight upwind (±20°), by distance (3 h NO₂ lifetime at
  that day's wind speed), and by dilution.
- **Wind:** ERA5-Land at the nearest hub, 11 UTC. Days with wind below 2 m/s are dropped.

**Regression.** Daily NO₂ (TROPOMI NRTI, Apr–Sep 2021–2025, 985,104 cell-days) is regressed on the two exposures.
- Fixed effects: one per cell (permanent features of the place) and one per day × region (regional weather and
  background).
- SEs are clustered by week.
- The land term removes the city's contribution statistically.

**Choice of ship map.**
- With both ship maps in one model, EMODnet keeps the effect (t = 10.7) and EDGAR shipping drops to nothing
  (t = −1.8, p = 0.07).
- EMODnet also explains more of the NO₂ variation (within-R² 1.67% vs 1.11%).
- EMODnet is therefore the main ship map; EDGAR is reported as a robustness check.

## Results

### 1. Ship NO₂ reaches the coast

**Main effect:** upwind ship traffic raises NO₂ (t = 11.0).

**Permutation test:**
- Each day's wind was replaced by another day's wind from the same month, 200 times.
- None of the 200 shuffled runs came close: p = 0.005.
- The real effect is about 16 SD above the shuffled mean.

**Falsification:** ships *downwind* have only a small effect, about −1/8 of the upwind effect (t = −2.1; t = −1.95
with the air-mass control).

**Sensitivity:** the ship effect is significant in every sensitivity run (t = 9.2 to 13.5):
- OFFL product;
- all year;
- lifetimes of 2 h and 5 h;
- 30° plume spread;
- a fixed 50 km decay;
- cell × month fixed effects;
- land-only or sea-only receptor cells;
- an air-mass control for how much land versus sea the air crossed.

### 2. Ship NO₂ on the coast (Apr–Sep mean)

| Area (WorldCover land fraction) | Cells | Ship NO₂ (µmol m⁻²) | Ship share of NO₂ |
|---|---|---|---|
| Open sea (< 5% land) | 734 | 0.36 | 2.5% |
| Coast, sea side (5–50%) | 204 | 0.56 | 3.7% |
| Coast, land side (50–95%) | 363 | 0.58 | 3.7% |
| Inland (> 95%) | 414 | 0.42 | 2.7% |

- In the top 5% of coastal cells, ships add 1.6 µmol m⁻², about 10% of NO₂. The maximum is 14%.
- The highest values are in the Stockholm archipelago and on the Stockholm–Åland sea.

### 3. Ship NO₂ at each port (within 15 km, 95% CI)

| Hub | Ship NO₂ (µmol m⁻²) | Share of the hub's NO₂ | Lanes only (ships > 15 km from hubs) | EDGAR ship map (robustness) |
|---|---|---|---|---|
| Stockholm | **1.83** [1.50, 2.16] | **~10%** | 1.46 (8%) | 0.61 (3%) |
| Turku | **0.59** [0.48, 0.69] | **~3%** | 0.46 (2%) | 0.44 (2%) |
| Naantali | **0.47** [0.38, 0.55] | **~3%** | 0.47 (3%) | 0.45 (3%) |
| Mariehamn | **0.57** [0.47, 0.67] | **~4%** | 0.58 (4%) | 0.91 (7%) |

- The air-mass control changes these values by at most 0.05 µmol m⁻².
- Most of Stockholm's ship NO₂ comes from the archipelago lanes, not the city harbour: with only ships more than
  15 km away it is still 8%.

### 4. Connection to the earlier results

- **Ship NO₂ is spread along the coast.** The ship part of the near-minus-ring enhancement is 0.1–0.4 µmol m⁻² at
  Turku, Naantali and Mariehamn; at Stockholm it is 1.3 µmol m⁻², or 30% of its enhancement. That is why
  hub-vs-background tests can't see ships, and why the local enhancement is city-dominated.
- **Mariehamn:** ships add only 0.1 µmol m⁻² more there than in its surroundings, far below the ~1.8 µmol m⁻²
  detection threshold. This is consistent with the hub null.
- **Sunday test:** the ship shares stay well below the upper limits it gives (≤ 45–69% of the enhancement).

## Meaning

Shipping measurably raises NO₂ along the Baltic coast:
- about **3–4% on average**, and up to about **10%** in the busiest areas;
- the highest values are around Stockholm and its archipelago lanes;
- the effect is larger at the shoreline and smaller inland.

## Limitations

- **Advected part only.** The method captures ship NO₂ carried in from outside each cell. Ships at berth inside the
  hub's own cell can't be separated from the city.
- **Partial model capture.** The model uses only day-to-day, wind-dependent variation. Its land term reproduces only a
  small part of the city enhancement, because local omnidirectional NO₂ is absorbed by the cell fixed effect.
- **Linearity.** Contributions are a linear extrapolation from day-to-day variation to mean levels.
- **Ship traffic data.** EMODnet vessel density is traffic hours, not emissions: all vessel types count by time at
  sea, and 2025 isn't published yet (2021–2024 mean used).
- **Wind.** It comes from 4 hub points, not a full grid.
- **Column, not ground level.** The satellite measures the total column, not the ground-level concentration that
  people breathe.

## Reproduce

```bash
.venv/bin/python scripts/hubs_2021_2025/ship_transport.py --run-dir data/runs/hubs_2021_2025_20261206   # ~3 min
.venv/bin/python scripts/hubs_2021_2025/make_paper_figures.py
```
