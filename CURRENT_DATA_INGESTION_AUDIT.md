# Current Data Ingestion Audit

**Scope:** how data enters the project today and becomes the analysis-ready grid × week panel.
**Method:** read-only inspection of the code under `src/` and `config/`, plus profiling of the parquet files committed under `data/` and `processed/`. No pipeline was executed and no files other than this report were changed.
**Audit date:** 2026-11-19 (commit `14eaa88`).

---

## 1. Summary

The project has **two ingestion layers** that were built at different times and are chained together:

| Layer | Code | What it actually retrieves | Role in the final panel |
|---|---|---|---|
| **A. REST/API ingestion** | `src/ingestion/*`, `src/run_ingestion.py`, `src/extract_sentinel_weekly_features.py`, `src/fetch_online_data.py` | Mostly **metadata**: EMODnet WMS capabilities, HELCOM ISO‑19139 records and the Sentinel Hub STAC catalogue. The only measurements are Sentinel Hub weekly spectral statistics | Defines the **grid cells and weeks** of the panel (`data/master_dataset.parquet`) |
| **B. Google Earth Engine (GEE) extraction** | `src/data_sources/*` | **Measurements**: Sentinel‑2 water‑quality indices, Sentinel‑5P NO₂, Sentinel‑1 dark‑water proxy, Sentinel‑2 land NDVI | Supplies most analytical features in `processed/features_ml_ready.parquet` |

Vessel density comes from **EMODnet annual GeoTIFFs**, sampled at cell centroids. Wind comes from **Open‑Meteo (ERA5 archive)**, fetched only inside specific analysis scripts.

**The most important findings** (details in §10):
1. **40% of grid cells (126 of 315) are artefacts.** They were created from metadata bounding-box centroids that lie outside the Baltic, as far away as 0°N 0°E, and they propagate into every downstream dataset.
2. **Grid-ID collisions in the Sentinel Hub extractor.** Floating-point stepping maps about 300 study-area cells onto 224 IDs, and 68 of those IDs hold two different cells' data.
3. **The S2 water-quality indices have no water mask**, so land pixels contaminate the "water quality" values in coastal cells. Their coverage is also low: 18% of rows are non-null.
4. **Vessel density is annual.** It is constant across all 51 weeks for each cell, so it carries no weekly variation.
5. **The raw vessel-density GeoTIFFs are not in the repo** (`data/downloads/` is gitignored and absent), so `modeling_dataset.parquet` cannot be rebuilt from this checkout.

---

## 2. Data sources and APIs

| # | Source | Access method / endpoint | Auth | Code |
|---|---|---|---|---|
| 1 | **EMODnet Human Activities and Bathymetry, WMS** | `https://ows.emodnet-{bathymetry,humanactivities}.eu/wms?…GetCapabilities` | none | `src/ingestion/emodnet_client.py` |
| 2 | **EMODnet vessel-density catalogue record and ZIP assets** | `https://ows.emodnet-humanactivities.eu/geonetwork/srv/api/records/0f2f3ff1-…`, then `attachments/*Avg.zip` (first 6 only) | none | `src/fetch_online_data.py` |
| 3 | **HELCOM metadata catalogue (GeoNetwork)** | `https://metadata.helcom.fi/geonetwork/srv/api/records/{uuid}/formatters/xml` (10 fixed UUIDs) and `/records?from=1&to=50` | none | `src/ingestion/helcom_client.py`, `src/fetch_online_data.py` |
| 4 | **HELCOM MADS downloads** | `https://maps.helcom.fi/website/MADS/download/?id=…` (first 5, saved as `.bin`) | none | `src/fetch_online_data.py` |
| 5 | **Sentinel Hub catalogue (STAC)** | `services.sentinel-hub.com/api/v1/catalog/1.0.0/search`, `sentinel-2-l2a`, cloud < 30% | OAuth2 client credentials | `src/ingestion/sentinel_client.py` |
| 6 | **Sentinel Hub Statistical API** | `services.sentinel-hub.com/api/v1/statistics` with an NDVI/NDWI/EVI/NDTI evalscript, `P1W` aggregation | OAuth2 | `src/extract_sentinel_weekly_features.py` |
| 7 | **Microsoft Planetary Computer STAC** | `planetarycomputer.microsoft.com/api/stac/v1/search` (S2 L2A, 2023, 200 items) | none | `src/fetch_online_data.py` (metadata only, not used downstream) |
| 8 | **GEE `COPERNICUS/S2_SR_HARMONIZED`**, water quality | `ee.ImageCollection` → weekly mean → `reduceRegions` | GEE | `src/data_sources/sentinel2_water_quality.py` |
| 9 | **GEE `COPERNICUS/S5P/NRTI/L3_NO2`** | `tropospheric_NO2_column_number_density` | GEE | `src/data_sources/no2_gee_pipeline.py` |
| 10 | **GEE `COPERNICUS/S1_GRD`** (IW, VH/VV) | weekly median VH, regional p20 threshold | GEE | `src/data_sources/sentinel1_oil_pipeline.py` |
| 11 | **GEE `COPERNICUS/S2_SR_HARMONIZED`**, land NDVI | NDWI ≤ 0 land mask | GEE | `src/data_sources/land_impact/sentinel2_land_metrics.py` |
| 12 | **Open‑Meteo ERA5 archive** | `archive-api.open-meteo.com/v1/archive`, hourly `wind_speed_10m`, `wind_direction_10m` | none | `src/analysis/run_land_pollution_drivers_wind.py` (reused by `run_coastal_wind_transport.py`) |
| 13 | **Natural Earth 110 m land and coastline** | `naciscdn.org/naturalearth/110m/physical/ne_110m_land.zip`, `raw.githubusercontent.com/nvkelso/natural-earth-vector/…` | none | `src/human_impact_distance_analysis.py`, `src/visualize_global_maps.py`, plotting scripts |
| 14 | **Port coordinates** (manual) | `data/aux/baltic_ports.csv`: Stockholm, Turku, Naantali, Mariehamn, Helsinki | n/a | hand-curated |

There is **no AIS feed and no in‑situ water-quality data**. The `chlorophyll_a_insitu` and `eqrs_score` validation features in `FEATURE_CATALOG` (`src/pipeline/run_full_pipeline.py`) are never populated.

---

## 3. Ingestion scripts and execution order

The canonical order is reconstructed from the code. No single script runs it end to end.

```
 (1) python src/run_ingestion.py --mode scheduled         # Layer A metadata → data/raw, data/processed/<src>/<dataset>/<date>/
 (2) python src/extract_sentinel_weekly_features.py        # Sentinel Hub weekly stats → data/processed/sentinel/spectral_weekly/<date>/
 (3) python src/fetch_online_data.py                       # EMODnet ZIPs → data/downloads/emodnet/ (manual unzip → data/downloads/emodnet_extracted/)
 (4) python src/build_master_dataset.py                    # → data/master_dataset.parquet  (defines grid × week panel)
 (5) python src/build_modeling_dataset.py                  # + vessel density from GeoTIFFs, lags, delta_ndti → data/modeling_dataset.parquet
 (6) python src/pipeline/run_full_pipeline.py [--force-refresh] [--land-impact]
        ├─ GEE extractors (read grids/weeks from modeling_dataset.parquet) → data/aux/*.parquet
        ├─ vessels slice of modeling_dataset                              → data/intermediate/vessels.parquet
        ├─ outer merge on (grid_cell_id, week_start_utc)                  → processed/merged_dataset.parquet
        └─ feature engineering                                            → processed/features_ml_ready.parquet
 (7) src/run_final_pipeline.py wraps (6) and snapshots everything to final_run/ (force-refresh is ON by default)
 (8) analysis scripts (e.g. src/analysis/run_final_thesis_turku_mariehamn.py) add wind and distance features at analysis time
```

Other entry points:
- `src/data_sources/run_eo_pipeline.py` runs only NO₂ and S1, then the science-gate validation.
- `src/analysis/expand_grid_for_stockholm.py` adds Stockholm-vicinity cells (lat 58.5–60.0, lon 16.5–19.5) and re-extracts NO₂ and S2 into `processed/run_stockholm_grid_expanded/`.
- `src/run_final_pipeline_stockholm_fixed.py` is a variant of (7).
- `src/sentinel_test.py` is a Sentinel Hub smoke test using the `process` API.
- The legacy `src/eda_pipeline.py` and `notebooks/01_data_loading_and_eda.ipynb` read `data/sample_water_quality.csv`, a synthetic Karachi sample unrelated to the Baltic study.

**Dependency loop:** step 6 takes its grid and week list from `modeling_dataset.parquet`. That file inherits its grids from the Layer A metadata (step 4), so metadata artefacts determine where GEE samples (see §10.1).

---

## 4. File formats and storage locations

| Stage | Location | Format | Partitioning / notes |
|---|---|---|---|
| Raw API responses | `data/raw/<source>/<dataset>/<YYYY-MM-DD>/<sig16>.parquet` | Parquet, 1 row per call, JSON payload string | key = SHA‑256 of the request (first 16 chars) |
| API call log | `data/raw/_logs/api_calls.jsonl` | JSONL | append-only |
| Run manifests | `data/raw/_logs/run_manifest_<run_id>.json` | JSON | includes config snapshot and the "no fake data" check |
| Standardised records | `data/processed/<source>/<dataset>/<date>/<sig16>.parquet` | Parquet, common 11-column schema | 31 files today (EMODnet 199 records, HELCOM 21) |
| Sentinel Hub spectral | `data/processed/sentinel/spectral_weekly/<date>/spectral_weekly.parquet` | Parquet | 10,576 rows, 224 grid IDs, 46 weeks |
| Ad-hoc fetches | `data/raw/sentinel2_stac_items.{json,csv}`, `emodnet_vessel_density_*`, `helcom_records_page1*` | JSON / CSV / TXT | outputs of `fetch_online_data.py` |
| Downloaded rasters | `data/downloads/emodnet/*.zip`, `data/downloads/emodnet_extracted/**/vesseldensity_XX_YYYY.tif` | ZIP / GeoTIFF | **gitignored, absent from checkout** |
| Raster summary | `data/processed/emodnet_tiff_summary.csv` | CSV | per-file statistics |
| Panel | `data/master_dataset.parquet` | Parquet | schema doc in `docs/master_dataset_schema.md` |
| Modelling panel | `data/modeling_dataset.parquet`, `data/modeling_dataset_human_impact.parquet` | Parquet | |
| GEE layers | `data/aux/{sentinel2_water_quality,no2_grid_week,sentinel1_oil_slicks,sentinel2_land_metrics}.parquet` and a `*_validation.json` for each | Parquet / JSON | **deleted by `--force-refresh`** (only `baltic_ports.csv` is kept) |
| Intermediate copies | `data/intermediate/*.parquet` | Parquet | |
| Final datasets | `processed/merged_dataset.parquet`, `processed/features_ml_ready.parquet` | Parquet | |
| Run snapshots | `final_run*/`, `full_fresh_20260509/`, `full_refresh_20260510_102057/`, `processed/final_run_stockholm_fixed_20260505_1356/` | mixed | full copies, no single "current" pointer |
| Caches | `data/aux/natural_earth_coast_cache/`, `processed/basemap_cache/` | GeoJSON / ZIP | |
| Validation | `data/validation/*.json` | JSON | |

---

## 5. Geographic and temporal coverage

**Configured area of interest (AOI):** bbox `[19.5, 59.7, 22.5, 60.7]` (Åland Sea / Archipelago Sea, Mariehamn to Turku). This is set in `config/ingestion_sources.yaml` and hard-coded again in `extract_sentinel_weekly_features.py`.

**Actual panel footprint (`master_dataset.parquet`):**

| | Value |
|---|---|
| Grid cells | 315 (0.1°) |
| …inside the AOI | 189 |
| …outside the AOI | **126**: EMODnet and HELCOM metadata bbox centroids from lat −0.75 to 63.05 and lon −24.35 to 22.45 |
| Weeks | 51 Monday-start weeks, 2023‑01‑01 → 2023‑12‑17 |
| Rows | 16,065 (balanced 315 × 51) |
| Stockholm-expanded variant | 838 cells × 51 weeks = 42,738 rows |

**Temporal window:** calendar year 2023 only. The last two weeks of December are not in the panel, and the Sentinel Hub layer has 46 of 51 weeks with data.

Other inconsistencies:
- `fetch_online_data.py` queries a much larger bbox, `[10, 53, 30, 66]`.
- Wind is fetched at the K‑means cluster centroids of whatever grid it receives, so the 126 artefact cells skew those centroids.

---

## 6. Preprocessing, filtering and aggregation

### Layer A (`src/ingestion/`, `build_master_dataset.py`)
- **HTTP:** client-side throttling (0.6–0.8 requests/s) and retries with exponential backoff on 429/5xx (`base.py`).
- **Standardisation** (`standardize.py`): every record becomes a lat/lon **point at its bbox centroid**. Records without coordinates are dropped. Timestamps are normalised to UTC.
- **HELCOM deduplication:** only the latest `ingested_at_utc` row is kept for each (dataset × catalogue UUID).
- **Gridding:** `floor((lat+90)/0.1)`, `floor((lon+180)/0.1)` gives `g0.100_r{row}_c{col}`.
- **Week bucketing:** UTC Monday floor. The canonical week list is the range between the first and last Sentinel week in 7‑day steps.
- **Joins:** Sentinel uses (week, grid). EMODnet is static per grid and broadcast across all weeks. For HELCOM, each record's bbox is intersected with all cell centroids and the result is broadcast across all weeks.
- **Sentinel Hub spectral:** one Statistical API request per cell (64×64 px, `P1W`, maxCloudCoverage 30). It returns mean and p50 for NDVI, NDWI, EVI and NDTI (`NDTI=(B4−B3)/(B4+B3)`). The only mask is `dataMask`: no SCL cloud or shadow mask and no water mask.

### Modelling layer (`build_modeling_dataset.py`)
- **Vessel density:** for each cell and calendar year, the code samples every `vesseldensity_XX_YYYY.tif` (all ship types) at the cell centroid and **sums** the values. Nodata is excluded, and a cell with no valid sample gets NaN.
- **Lags:** t‑1 and t‑2 for the spectral indices and vessel density, computed with a per-cell `shift`.
- **Target:** `delta_ndti = ndti(t+1) − ndti(t)`, only where both values exist.
- **Seasonality:** `week_of_year`, with `week_sin` and `week_cos` computed over a 53‑week period.
- No imputation and no scaling.

### Layer B (GEE extractors)

| Layer | Collection | Scene filter | Pixel mask | Temporal composite | Spatial reducer | Scale |
|---|---|---|---|---|---|---|
| S2 water quality | S2_SR_HARMONIZED | CLOUDY_PIXEL_PERCENTAGE ≤ 60, ≤ 500 images/week | SCL ≠ {3, 8, 9, 10} | **mean** | mean, stdDev, median | 60 m |
| S2 land NDVI | S2_SR_HARMONIZED | ≤ 60%, ≤ 150 images/week | SCL as above **and NDWI ≤ 0 (land)** | mean | mean, stdDev, median | 200 m |
| NO₂ | S5P/NRTI/L3_NO2 | none (relies on GEE L3 QA filtering) | none | mean of daily images | mean, stdDev | 3500 m |
| S1 dark water | S1_GRD, IW, VH | dual-pol / VH-only checks | none | **median** VH | mean and sum of `VH < p20(study bbox)` | 30 m (thresholds at 200 m) |

All four use the same **sampling region**: an axis-aligned rectangle of **centroid ± 0.1°**. That is 0.2° × 0.2°, twice the cell's width (four times its area), so neighbouring regions overlap.

### Merge and feature engineering (`run_full_pipeline.py`)
- **Merge:** sequential **outer** merge on `(grid_cell_id, week_start_utc)`. Before merging, each source is deduplicated with `keep="last"`.
- **Derived features:**
  - `NO2_mean`, plus `NO2_trend` (first difference per cell)
  - `vessel_density` (copy of `vessel_density_t`)
  - `detection_score` (the S1 proxy)
  - `nan_ratio_row`
  - port distance and exposure
  - coastal exposure bands and scores
  - composite indices: maritime pressure, atmospheric transfer, land response
  - interaction terms (vessel × NO₂, NO₂ × NDVI, vessel × NDVI lags 1–3)

---

## 7. Spatial and temporal resolutions

| Dataset | Native resolution | Aggregated to | Temporal native | Temporal panel |
|---|---|---|---|---|
| Panel grid | n/a | **0.1° × 0.1°** (≈ 5.5 km E–W × 11 km N–S at 60°N) | n/a | **weekly** (Mon, UTC) |
| Sentinel‑2 (Sentinel Hub) | 10–20 m | 64×64 px per cell | ~2–5 day revisit | P1W |
| Sentinel‑2 (GEE) | 10–20 m | reduced at 60 m (water) / 200 m (land) over a 0.2° box | ~2–5 days | weekly mean composite |
| Sentinel‑5P NO₂ | ~3.5 × 5.5 km | 3500 m over a 0.2° box | daily | weekly mean |
| Sentinel‑1 GRD | 10 m | 30 m over a 0.2° box | ~6–12 days | weekly median |
| EMODnet vessel density | 1 km (EPSG:3035) | **single point sample** at the cell centroid | **annual** (monthly-averaged layers summed over ship types) | replicated across all weeks |
| HELCOM / EMODnet metadata | dataset bbox | bbox ∩ cell centroids | static | replicated |
| Open‑Meteo wind | ERA5 ~0.25° | ≤ 8 K‑means cluster centroids | hourly | weekly mean u, v and speed |
| Natural Earth | 1:110 m | distance-to-coast | static | static |

---

## 8. Missing-data handling and quality checks

**Policy (stated in the code and consistently followed):** observational only, so missing values are never interpolated or imputed. A missing week or cell becomes an explicit NaN row. Exceptions:
- `sentinel_observation_count` and the `*_record_count` columns are filled with 0.
- `oil_slick_count_t` is set to 0 when no SAR image exists, while the probability stays NaN.
- The wind cluster lookup uses `fillna(0)`, so cells with no cluster silently receive **cluster 0's wind**.

**Missingness in the current committed data** (% NaN of all 16,065 rows):

| Column | % NaN |
|---|---|
| `ndwi/ndti/ndci/fai/b11_*` (GEE S2 water) | **81.8** (non-null in only 19.7% of AOI rows) |
| `ndvi_*` (GEE land NDVI) | **97.7** |
| `sentinel_*_mean` (Sentinel Hub) | 51.2 |
| `sentinel_*_median` (Sentinel Hub) | **100** (the API returned no percentiles, see §10.7) |
| `vessel_density_t` | 24.1 |
| `no2_mean_t` | 10.1 |
| `oil_slick_probability_t` | 5.4 |
| `delta_ndti` (target) | 65.7 |
| `no2_*`, `oil_slick_probability_t`, `distance_to_urban_proxy_km` in `modeling_dataset_human_impact.parquet` | 100 (stale file, never back-filled) |

**Quality checks that exist:**

| Check | Location | What it does |
|---|---|---|
| `validate_no_fake_data` | `src/ingestion/validation.py` | token scan for "synthetic/placeholder/fake_data" in payloads |
| Per-source `compute_validation` | GEE extractors | coverage % against the expected grid×week count |
| `quality_checks()` and preprocess diagnostics | `run_full_pipeline.py` | null %, constant columns, missingness/histogram/boxplot/correlation figures in `outputs/preprocessing_diagnostics/` |
| `global_validation` | `run_full_pipeline.py` | missing join keys, week count, "spatial flatness" |
| Science gate | `src/validation/validate_aux_layers.py` (via `run_eo_pipeline.py`) | NO₂ and S1 integrity rules; can exit 1 |
| Final dataset validation and anomaly audit | `src/validation/final_dataset_validation.py`, `final_data_anomaly_audit_and_fix.py` | post-hoc audits |
| QA report | `src/master_dataset_qa_report.py` → `data/validation/qa_report.json` | panel QA |

**Checks that are missing:** an AOI bounds check on grid cells, uniqueness of grid IDs against their geometry, physical value ranges for the indices, CRS and unit assertions, schema contracts between stages, and freshness or staleness checks when cached `data/aux/` files are reused.

---

## 9. Final datasets and schemas

### `data/master_dataset.parquet`: 16,065 × 35
Keys: `week_start_utc`, `grid_cell_id`, `grid_res_deg`, `grid_centroid_lat/lon`.
- **Sentinel Hub:** `sentinel_observation_count` (valid-pixel count, max 16,384, *not* a scene count), `sentinel_{ndvi,ndwi,evi,ndti}_{mean,median}`, `sentinel_raw_refs`, `sentinel_feature_ids`, `sentinel_first/last_record_ts`, `sentinel_record_count`.
- **HELCOM:** `helcom_record_count`, `helcom_raw_refs`, `helcom_feature_ids`, `helcom_titles`, `helcom_first/last_record_ts`.
- **EMODnet:** `emodnet_record_count[_static]`, `emodnet_raw_refs_static`, `emodnet_feature_ids_static`, `emodnet_first/last_record_ts_static`.
- **Flags and provenance:** `has_sentinel`, `has_emodnet`, `has_helcom`, `provenance_json`.
- Full description: `docs/master_dataset_schema.md`.

### `data/modeling_dataset.parquet`: 16,065 × 29
`grid_cell_id, week_start_utc, grid_res_deg, grid_centroid_lat, grid_centroid_lon, week_of_year, week_sin, week_cos, vessel_density_t[, _t_minus_1, _t_minus_2], sentinel_{ndvi,ndwi,evi,ndti}_mean_t[, _t_minus_1, _t_minus_2], sentinel_observation_count_t, delta_ndti, has_valid_delta_ndti, has_sentinel, has_emodnet, has_helcom`

### `data/aux/*.parquet`: 16,065 rows each, keyed `(grid_cell_id, week_start_utc)`
- `sentinel2_water_quality`: `{ndwi,ndti,ndci,fai,b11}_{mean,median,std}`
- `no2_grid_week`: `no2_mean_t, no2_std_t` (mol/m²)
- `sentinel1_oil_slicks`: `oil_slick_probability_t` (fraction of pixels darker than the regional p20), `oil_slick_count_t`
- `sentinel2_land_metrics`: `ndvi_{mean,median,std}`

### `processed/merged_dataset.parquet`: 16,065 × 27
The vessel slice plus all aux columns above.

### `processed/features_ml_ready.parquet`: 16,065 × 46 (the **analysis-ready dataset**)
The merged columns, plus:
- `NO2_mean, NO2_trend, vessel_density, detection_score, nan_ratio_row`
- `nearest_port, distance_to_port_km, port_exposure_score`
- `distance_to_nearest_high_vessel_density_cell, coastal_exposure_band, coastal_exposure_score`
- `maritime_pressure_index, atmospheric_transfer_index, land_response_index`
- `vessel_x_no2, no2_x_ndvi, vessel_x_ndvi_lag{1,2,3}`

Variant: `processed/run_stockholm_grid_expanded/features_ml_ready_stockholm_expanded.parquet` (42,738 × 49). It adds `sentinel_{ndwi,ndti,ndvi}_mean_t`; the S1 proxy is 100% NaN there.

Wind columns (`wind_u_mean, wind_v_mean, wind_speed_mean, wind_direction_*, wind_cluster_id, wind_data_source`) are **not** stored in any panel. Each analysis script adds them at runtime.

---

## 10. Identified limitations

### Correctness and data integrity
1. **Artefact grid cells (high impact).** `standardize.py` turns every EMODnet WMS layer and HELCOM record into a point at its bbox centroid, and `build_master_dataset.py` makes each such point a panel cell. Result: 126 of 315 cells lie outside the AOI (Gulf of Guinea, Bay of Biscay, North Sea…). They receive real GEE NO₂ values (94% non-null outside the AOI) and vessel samples, they bias any statistic that is not filtered to the AOI, they skew the K‑means wind clusters, and they waste GEE quota.
2. **Grid-ID collisions (high impact).** `generate_grid_cells` in `extract_sentinel_weekly_features.py` steps by `lat += 0.1` and IDs cells with float `//`. The 30 × 10 = 300 AOI cells collapse to 224 IDs, 68 IDs cover two distinct bboxes, and stored centroids can differ from the ID-derived centroid by a full cell (0.1°). `build_master_dataset` then averages two different cells' values under one ID.
3. **No water mask on the "water-quality" indices.** Neither the Sentinel Hub evalscript nor the GEE S2 water module masks land. In coastal and archipelago cells, NDTI, NDCI, FAI and NDWI therefore mix land and water pixels. The Sentinel Hub layer also has no cloud or shadow mask (only `dataMask`), and the GEE layer does not mask SCL 7 (unclassified/low cloud) or 11 (snow/ice).
4. **Overlapping sampling regions.** The GEE regions are ±0.1° around 0.1° cells, so adjacent cells share about 50% of their area. This creates spatial autocorrelation by construction and blurs gradients near ports.
5. **The S1 "oil slick probability" is a relative darkness quantile.** Because the threshold is the weekly p20 of the study bbox, about 20% of pixels are dark by definition (observed mean 0.27). There is no wind-speed or land mask and no look-alike rejection.
6. **Vessel density has no temporal signal.** It is an annual sum of monthly-average layers over ship types, sampled at one point and replicated for all 52 weeks (max 1 distinct value per cell). The `_t_minus_1/2` lags are therefore identical to `_t`, except at the year boundary.
7. **Median columns are always empty.** `sentinel_*_median` is 100% NaN. The stored Sentinel Hub responses contain no `percentiles` block at all (only min, max, mean, stDev and counts), although the request asks for `percentiles: {k: [50]}`. The parser then falls back to NaN.
8. **Wind fallback is silent.** Unmapped cells get cluster 0 via `fillna(0)`, and wind comes from at most 8 points for the whole region.
9. **Stale derived file.** `modeling_dataset_human_impact.parquet` has 100% NaN NO₂ and S1 columns, although the aux layers now exist.

### Reproducibility
10. **Raw rasters are missing.** `data/downloads/` is gitignored and absent, and the `*Avg.zip` → `emodnet_extracted/` unzip is a manual, undocumented step. Only the first 6 matching ZIPs are downloaded.
11. **The Earth Engine project ID is hard-coded** (`src/utils/ee_init.py: PROJECT_ID`). `GOOGLE_CLOUD_PROJECT`/`EE_PROJECT` are read only by the pre-flight probe in `run_final_pipeline.py` and by `expand_grid_for_stockholm.py`, not by the extractors.
12. **Destructive defaults.** `--force-refresh`, the default in `run_final_pipeline.py`, deletes everything in `data/aux/` and `data/intermediate/` except `baltic_ports.csv`. A silent stale-cache fallback is on by default.
13. **No orchestrator for steps 1–5.** Many sibling run folders (`final_run*`, `full_fresh_*`, `full_refresh_*`) exist with no pointer to which one is canonical.
14. **AOI and dates are duplicated** across the YAML config and hard-coded constants (`extract_sentinel_weekly_features.py`, `fetch_online_data.py`), and the bboxes differ.
15. **Unpinned dependencies.** `requirements.txt` has no versions and omits `requests`, which is used throughout. `datetime.UTC` requires Python ≥ 3.11; the venv uses 3.13.1.
16. Cached GEE parquets are reused without checking their grid and week set against the current `modeling_dataset.parquet`.

### Scope
17. **Single year, single season cycle (2023).** This limits interannual and seasonal inference.
18. Layer A metadata (EMODnet layer listings, HELCOM ISO records) contributes **no measured variables**. Its only effects are the `has_*` flags and the artefact cells.
19. There is no in-situ validation data (chlorophyll‑a, Secchi depth, turbidity) and no AIS at weekly or finer resolution. The NO₂ source is NRTI, not the reprocessed OFFL product.

---

## 11. Configuration, dependencies and environment

| Item | Where | Required for |
|---|---|---|
| `config/ingestion_sources.yaml` | rate limits, retries, WMS URLs, 10 HELCOM UUIDs, Sentinel Hub collection, cloud limit and default AOI/dates | `run_ingestion.py` |
| `SENTINELHUB_CLIENT_ID`, `SENTINELHUB_CLIENT_SECRET` | env | Sentinel Hub catalogue and statistics (steps 1–2) |
| `earthengine authenticate` + access to GCP project `clawd-bot-485923` | local credentials | all GEE extractors |
| `GOOGLE_CLOUD_PROJECT` / `EE_PROJECT` | env (partially honoured, see §10.11) | GEE probe, Stockholm expansion |
| `.env`, `.current_run.env` | gitignored | not read by code (no `dotenv` usage found) |
| `data/aux/baltic_ports.csv` | committed | port distance and exposure features |
| `dashboard/sources_local.py` | optional | dashboard only |
| Python packages | `requirements.txt` | pandas, numpy, pyarrow, geopandas, shapely, rasterio, pyproj, xarray, rioxarray, earthengine-api, scikit-learn, scipy, statsmodels, matplotlib, seaborn, plotly, folium, streamlit, networkx, pyyaml, jupyter (+ `requests`, not listed) |
| Network access | n/a | all sources in §2; Natural Earth is cached after the first fetch |

---

## 12. Data flow diagram

```
                      ┌──────────────── Layer A (REST) ───────────────────┐
EMODnet WMS caps ─┐   │                                                   │
HELCOM ISO XML ───┼─► src/ingestion/* ─► data/raw/…/<sig>.parquet         │
SH STAC catalog ──┘   │        └─ standardize (bbox→centroid point) ─► data/processed/<src>/…
                      │                                                   │
SH Statistical API ─► extract_sentinel_weekly_features.py ─► data/processed/sentinel/spectral_weekly/
                      └───────────────────────────────┬───────────────────┘
                                                      ▼
                                   build_master_dataset.py  (0.1° grid × Mon-week, 2023)
                                                      ▼
                                       data/master_dataset.parquet  (315 cells × 51 wks)
EMODnet ZIP ─► (manual unzip) ─► vesseldensity_*.tif ─┤
                                                      ▼
                                 build_modeling_dataset.py  (vessel sample, lags, Δ NDTI)
                                                      ▼
                                       data/modeling_dataset.parquet ──┐ (grids + weeks)
                                                                       ▼
                      ┌──────────── Layer B (GEE, run_full_pipeline.py) ────────────┐
                      │ S2 water quality ─► data/aux/sentinel2_water_quality.parquet │
                      │ S5P NO₂          ─► data/aux/no2_grid_week.parquet           │
                      │ S1 dark water    ─► data/aux/sentinel1_oil_slicks.parquet    │
                      │ S2 land NDVI     ─► data/aux/sentinel2_land_metrics.parquet  │
                      └──────────────────────────────┬───────────────────────────────┘
                                                     ▼  outer merge (grid, week)
                                     processed/merged_dataset.parquet
                                                     ▼  feature engineering (+ ports, Natural Earth)
                                     processed/features_ml_ready.parquet   ◄── ANALYSIS-READY
                                                     ▼
                     analysis scripts (+ Open-Meteo wind per K-means cluster, at runtime)
                                                     ▼
                                      outputs/…, final_run*/…
```
