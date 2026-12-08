# Data Ingestion Standards

**Project:** maritime environmental research for Stockholm, Åland and Turku, 2021–2025
**Status:** design for review. Nothing has been implemented, downloaded or modified.
**Version:** 0.1 (2026-11-19)
**Supersedes:** the ad-hoc ingestion described in `CURRENT_DATA_INGESTION_AUDIT.md`. The legacy pipeline and its outputs stay untouched; the authoritative legacy run is archived in `archive/AUTHORITATIVE_FINAL_RUN_20260510/`.

Requirement keywords: **MUST** is mandatory and enforced by code or validation, **SHOULD** is the default unless a documented exception exists, **MAY** is optional.

---

## Contents
1. [Design goals and lessons from the audit](#1-design-goals-and-lessons-from-the-audit)
2. [Study domain](#2-study-domain)
3. [Data lifecycle and directory structure](#3-data-lifecycle-and-directory-structure)
4. [Identifiers, runs and idempotency](#4-identifiers-runs-and-idempotency)
5. [Raw data preservation](#5-raw-data-preservation)
6. [Cleaning](#6-cleaning)
7. [Normalisation](#7-normalisation)
8. [Common metadata schema](#8-common-metadata-schema)
9. [Data quality and validation rules](#9-data-quality-and-validation-rules)
10. [Framework architecture](#10-framework-architecture)
11. [Implementation plan](#11-implementation-plan)
12. [Decisions needed before implementation](#12-decisions-needed-before-implementation)

---

## 1. Design goals and lessons from the audit

Every rule here is meant to prevent a defect we actually found in the legacy system.

| Legacy defect (audit §) | Standard that prevents it |
|---|---|
| 126 of 315 grid cells came from metadata bbox centroids outside the study area (§10.1) | Metadata records never create spatial units. Cells come only from the reference grid (§2.3). Rule `G-005` validates against the area of interest (AOI) |
| Float stepping created grid-ID collisions (§10.2) | Cell IDs are computed by integer arithmetic in a projected CRS (§2.3). Rule `S-002` checks that IDs are unique and agree with geometry |
| "Water quality" indices mixed land pixels (§10.3) | A versioned land/sea mask is reference data. Rule `G-006` flags marine variables observed on land |
| Overlapping 0.2° sampling boxes (§10.4) | The spatial support (point, pixel or cell) is recorded explicitly per record (`spatial_support`, `area_m2`) |
| `--force-refresh` wiped caches; run summaries contradicted the logs (§10.12, archive report §3) | Raw data and runs are immutable. Manifests are generated from what actually ran, never from a pre-flight guess |
| GEE project hard-coded; env vars ignored (§10.11) | One configuration source per run. Its hash goes into the manifest; secrets come only from the environment |
| Reused caches never checked against the current grid and weeks (§10.16) | Run fingerprint and idempotency (§4.3). Inputs are referenced by checksum |
| Raw vessel GeoTIFFs lost and not reproducible (§10.10) | Raw files get a checksum, a sidecar and a file index (§5). Their loss is detectable |
| Annual vessel data broadcast to weekly rows as if weekly (§10.6) | `time_start_utc` and `time_end_utc` keep the native temporal support. Broadcasting happens only in the curated layer, and is labelled there |
| A silent `fillna(0)` gave unmapped cells another cluster's wind (§8) | No imputation. Missing values get an explicit `missing_reason` (§6.4) |

**Scope:** the framework covers acquisition up to the **standardised** layer. Building analysis panels (grid × week fusion) is a downstream *curated* layer. Its directory is reserved here; its design is a separate document.

---

## 2. Study domain

### 2.1 Area of interest (proposed, to be confirmed)

| Zone ID | Description | Proposed bounds (WGS84, lon/lat) |
|---|---|---|
| `STO` | Stockholm archipelago and approaches (Landsort to Söderarm) | 17.6 – 19.6 E, 58.7 – 59.9 N |
| `ALA` | Åland islands and Sea of Åland | 19.0 – 21.2 E, 59.7 – 60.6 N |
| `TKU` | Turku and the Archipelago Sea | 21.0 – 23.0 E, 59.7 – 60.9 N |
| `AOI` | Union study extent (zones plus connecting waters) | **17.5 – 23.0 E, 58.7 – 61.0 N** |

- The AOI MUST be stored as versioned **polygons** (GeoPackage) in `reference/aoi/`, not just bboxes. Zone polygons MAY overlap. `aoi_zone` holds every zone a record falls in.
- Records outside the AOI are **flagged, not dropped** (`G-005`). A configurable acquisition buffer (default 10 km) avoids clipping features at the edge.

### 2.2 Temporal domain
- **Study window:** `2021-01-01T00:00:00Z` to `2025-12-31T23:59:59Z` (inclusive). Records outside it are flagged (`T-002`).
- Native temporal resolution is preserved. Aggregation to weeks or months is a curated-layer concern. If weeks are used, they MUST be ISO 8601 weeks (Monday start, UTC). Note that ISO week 1 of 2021 starts on 2021‑01‑04.

### 2.3 Spatial reference
| Purpose | CRS | Why |
|---|---|---|
| Storage and exchange of coordinates | **EPSG:4326** (WGS84 lon/lat) | universal; required by the standards |
| Areas, gridding, buffers | **EPSG:3035** (ETRS89‑LAEA Europe) | equal-area; covers both Sweden and Finland in one CRS; native CRS of the EMODnet vessel-density and EEA reference grids |
| Distances (e.g. distance to port or coast) | **geodesic** on WGS84 (`pyproj.Geod`) | exact at any range; avoids projection distortion |
| National products, if delivered so | EPSG:3006 (SWEREF99 TM), EPSG:3067 (ETRS-TM35FIN) | accepted as *native* CRS only; reprojected during standardisation |

- **Reference grid:** EEA reference grid in EPSG:3035 at **1 km**, with IDs in EEA notation (`1kmE4700N4000`), aggregable to 5 km and 10 km. Cell IDs are derived by integer division of projected metres. Floats are never stepped.
- Grid resolution is a decision point (§12).

### 2.4 Time zones
The three areas use **different local time zones**:

| Area | IANA zone | Standard / summer |
|---|---|---|
| Stockholm | `Europe/Stockholm` | UTC+1 / UTC+2 |
| Åland | `Europe/Mariehamn` | UTC+2 / UTC+3 |
| Turku | `Europe/Helsinki` | UTC+2 / UTC+3 |

A naive local timestamp MUST be localised using the zone **stated by the source's documentation**, recorded in the source config. It is never inferred from the record's location. If the source documentation doesn't state it, the record is flagged `T-006`.

---

## 3. Data lifecycle and directory structure

### 3.1 Layers

| Layer | Contains | Values changed? | Mutability |
|---|---|---|---|
| `raw` | bytes exactly as delivered, original filenames | never | **write-once, read-only** |
| `intermediate` | parsed into Arrow/Parquet (or COG / Zarr for rasters); original column names, units and timestamps; lineage columns added | no (format conversion only) | immutable per run |
| `cleaned` | QC flags, missing-data reasons, exact duplicates removed (ledgered), invalid values nulled with originals retained | flags only; nothing silently removed | immutable per run |
| `standardised` | common schema: UTC, EPSG:4326, canonical variable names, units and dtypes; schema contract enforced | normalised | immutable per run |
| `curated` *(reserved)* | analysis-ready panels (grid × time) | derived | immutable per run |

Data only moves forward. A layer reads only the layer before it, plus `reference/`.

### 3.2 Directory layout

The new data root is **`datastore/`**, kept separate from the legacy `data/`, `processed/` and `outputs/` so old and new outputs can't mix.

```
datastore/
├── reference/                         # versioned inputs that are not observations
│   ├── aoi/        aoi_v1.gpkg            (zones STO, ALA, TKU, AOI)
│   ├── grid/       eea_grid_1km_v1.gpkg   (EPSG:3035)
│   ├── landsea/    landsea_mask_v1.gpkg   (high-resolution coastline, source + version recorded)
│   ├── ports/      ports_v1.csv
│   └── reference_index.json               (sha256 + provenance for each file above)
│
├── raw/<source_id>/<dataset_id>/<dataset_version>/
│       acquired=<YYYY-MM-DD>/<original_filename>
│       acquired=<YYYY-MM-DD>/<original_filename>.meta.json   (sidecar, §8.2)
│
├── intermediate/<source_id>/<dataset_id>/run=<run_id>/part-*.parquet
│
├── cleaned/<source_id>/<dataset_id>/run=<run_id>/
│       data/part-*.parquet
│       excluded/part-*.parquet          (exact duplicates; reason per row)
│       cleaning_ledger.parquet          (every operation, §6.5)
│
├── standardised/<source_id>/<dataset_id>/run=<run_id>/
│       year=<YYYY>/month=<MM>/part-*.parquet
│
├── curated/                            (reserved; separate design)
│
├── manifests/
│   ├── catalog/<source_id>__<dataset_id>.yaml      (dataset metadata, §8.1)
│   ├── files/raw_file_index.parquet                (one row per raw file, §8.2)
│   ├── runs/<run_id>.json                          (run manifest, §8.3)
│   └── current/<source_id>__<dataset_id>.json      (pointer to the latest validated run)
│
├── validation/<run_id>/
│       validation_report.json
│       validation_report.md
│       failures/<rule_id>.parquet                  (sampled failing records)
│
└── logs/<run_id>.jsonl                             (structured, one event per line)

config/ingestion/
├── domain.yaml              (AOI, window, CRS, grid, zone tz table)
├── units.yaml               (canonical units + conversion rules, §7.3)
├── variables.yaml           (canonical variable registry + valid ranges, §9.4)
├── qc_rules.yaml            (rule thresholds and severities)
└── sources/<source_id>.yaml (endpoints, datasets, versions, native CRS/tz, mappings)

src/ingest/                  (new package; legacy src/ untouched, §10)
tests/ingest/                (unit + fixture-based end-to-end tests)
```

**Version control:**
- **Tracked in git:** `config/ingestion/`, `src/ingest/`, `tests/ingest/`, `datastore/manifests/catalog/`, `datastore/reference/reference_index.json`.
- **Not tracked:** large data in `raw`, `intermediate`, `cleaned`, `standardised` and `curated`.

**Publishing a run:** the `current/` pointer replaces symlinks, which break on some filesystems and in archives. A run becomes "current" only after its validation passes. Older runs stay in place.

---

## 4. Identifiers, runs and idempotency

### 4.1 Identifiers

| ID | Format | Derivation | Purpose |
|---|---|---|---|
| `source_id` | `snake_case` | registry, e.g. `copernicus_s2`, `emodnet_ha`, `smhi_shark` | provider/system |
| `dataset_id` | `snake_case` | registry, e.g. `s2_l2a`, `vessel_density_monthly` | product within a source |
| `dataset_version` | string | provider version, DOI version, processing baseline, or `retrieved-<date>` if the provider has none | detect upstream changes |
| `raw_file_id` | `sha256:<64 hex>` | SHA‑256 of the raw bytes | content identity; download dedup |
| `run_id` | `<UTC yyyymmddTHHMMSSZ>-<source_id>-<8 hex>` | timestamp + the first 8 hex of the run fingerprint | unique, sortable, human-readable |
| `record_id` | `<source_id>:<dataset_id>:<16 hex>` | first 16 hex of SHA‑256 over the canonical serialisation of the dataset's **natural key** (e.g. station + time + depth + variable; tile + datetime + band + cell) | stable across reruns; **independent of row order and run** |
| `cell_id` | EEA notation, e.g. `1kmE4700N4000` | integer floor of EPSG:3035 metres | spatial join key |

**Natural keys:** each dataset's natural key MUST be declared in its source config. A dataset without a declared natural key cannot be standardised.

### 4.2 Run fingerprint
```
fingerprint = sha256( source_id, dataset_id, dataset_version,
                      sorted(raw_file_ids), config_hash(source + domain + units + qc_rules),
                      code_version (git commit; dirty tree ⇒ hash of the diff),
                      dependency_lock_hash )
```

### 4.3 Idempotency rules
1. **Acquisition:** a remote asset whose bytes hash to an existing `raw_file_id` is not stored again. The file index records a further "seen" event (timestamp and URL) against the existing file.
2. **Processing:** if a successful run with the same fingerprint already exists, the new run is a **no-op**. It writes a short manifest with `status: "noop"` that points to the existing run, and no new records.
3. **Records:** within a run, `record_id` MUST be unique (`S-002`). Across runs, the same natural key always produces the same `record_id`, so "current" views never contain duplicates.
4. **Upstream change:** if a provider reissues data under the same key with different values, a new `dataset_version` is created. Records get `supersedes_run_id` lineage; the old run is kept.
5. **No overwrites:** writes go to a temporary path and are atomically renamed into the run directory. An existing run directory or raw file is never opened for writing, and the code refuses to do so.

---

## 5. Raw data preservation

- **R1. Immutable raw files (MUST).** Raw files are never edited, renamed in place, decompressed in place or re-encoded. Archives are kept; their extracted contents go to `intermediate/`, each with its own checksum.
- **R2. Original filenames (MUST).** The provider filename is kept verbatim. If it is unusable (empty, or clashes within the folder), the stored name is the `raw_file_id` and the original goes in the sidecar.
- **R3. Sidecar per file (MUST).** `<file>.meta.json` records the fields in §8.2: URL, request parameters, HTTP status, `ETag` / `Last-Modified`, download time, size, SHA‑256, dataset version, licence.
- **R4. Checksum verification (MUST).** SHA‑256 is computed while streaming the download. Where the provider publishes a checksum (MD5, SHA), it is also verified (`I-002`). Every processing run re-verifies the checksums of the raw files it reads (`I-001`).
- **R5. Read-only after acquisition (MUST).** Raw files are set to read-only once written.
- **R6. Credentials (MUST).** Credentials only come from environment variables or the OS keychain. They never appear in configs, sidecars, manifests or logs; URLs are redacted before logging.
- **R7. Bounded downloads (SHOULD).** Respect provider rate limits; retry with exponential backoff on 429 and 5xx responses; resume partial downloads; and record failed acquisitions in the run manifest rather than silently skipping them.

---

## 6. Cleaning

### 6.1 Principles
- **C1. Nothing silent (MUST).** Every row that enters `cleaned` either leaves in `data/` or `excluded/`. The run manifest checks `rows_in = rows_data + rows_excluded` (`P-002`).
- **C2. Flag rather than delete (MUST).** Invalid values are set to null in `value`. The original stays in `value_original`; `qc_flag` and `qc_reasons` explain why.
- **C3. No artificial interpolation (MUST).** No interpolation, gap-filling, smoothing or synthetic values happen at any layer up to `standardised`. (Any later gap-filling belongs to `curated`, must be opt-in, and must be labelled.)
- **C4. Deterministic (MUST).** The same input and configuration give byte-identical cleaned output (stable sort by `record_id`).

### 6.2 Duplicates

| Type | Definition | Action |
|---|---|---|
| **Exact duplicate** (`D-001`) | identical across *all* source fields (hash of the full original row) | keep the first by original order; move the others to `excluded/` with `reason=exact_duplicate` and `duplicate_of=<record_id>` |
| **Key duplicate, conflicting** (`D-002`) | same natural key, different values | keep **all**; set `qc_flag=3` (suspect) and add `key_conflict` to `qc_reasons`; report the count |
| **Near duplicate** (`D-003`) | same variable within configured space/time tolerances (e.g. one station reported by two providers) | flag only, with a cross-reference; resolved in `curated`, never here |

### 6.3 Invalid values
- **Coordinates:** unparseable; outside ±90/±180; exactly (0, 0); likely swapped lat/lon (the swap lands inside the AOI and the original doesn't); precision coarser than declared → null the geometry, flag fail, keep the record.
- **Timestamps:** unparseable; outside the study window; in the future relative to acquisition; end before start; ambiguous or non-existent local time around a daylight-saving switch → flag (and null if unparseable).
- **Values:** provider fill or sentinel codes (`-999`, `9999`, `NaN` strings, declared `_FillValue`) → null with `missing_reason=fill_value`. Outside the physically possible range → null, fail. Outside the plausible regional range → keep, suspect.

### 6.4 Missing-data indicators
Every value cell has a `missing_reason` (null when the value is present):

| Code | Meaning |
|---|---|
| `not_observed` | no observation exists for this key |
| `fill_value` | provider supplied a fill or sentinel code |
| `cloud_masked` | removed by the cloud or shadow mask (optical EO) |
| `land_masked` | removed by the land/sea mask for a marine variable |
| `no_coverage` | outside the sensor or provider footprint for that time |
| `qc_rejected` | nulled by a fail-level QC rule (see `qc_reasons`) |
| `below_detection` | reported as below the detection limit (limit kept in `detection_limit`) |
| `source_error` | provider-side error recorded in the raw data |

### 6.5 Cleaning ledger
`cleaning_ledger.parquet` has one row per operation per affected record:

`run_id, rule_id, rule_version, record_id, field, action (flag|nullify|exclude|convert), value_before, value_after, qc_flag, reason, timestamp_utc`

Aggregate counts per rule are copied to the run manifest and the validation report.

---

## 7. Normalisation

### 7.1 Time
| Column | Content |
|---|---|
| `time_start_utc`, `time_end_utc` | timezone-aware UTC (`timestamp[us, tz=UTC]`). For instantaneous observations, start equals end. For composites and aggregates, the native interval |
| `time_original` | the original timestamp **string** exactly as delivered |
| `tz_original` | IANA zone or a fixed offset (`+02:00`) if the source supplies one; `UTC` if explicit; null if unknown (then `T-006` is flagged) |
| `time_precision` | `second`, `minute`, `hour`, `day`, `month` or `year` |

### 7.2 Space
- `geometry` (WKB, **EPSG:4326**, GeoParquet metadata) plus convenience columns `lon` and `lat` (for points, or the centroid of polygons and pixels).
- `native_crs` is recorded. Reprojection uses `pyproj` with `always_xy=True` to prevent axis-order swaps; the transform pipeline string is logged once per run.
- `spatial_support` is one of `point`, `pixel`, `polygon`, `cell` or `swath_pixel`. `area_m2` is computed in EPSG:3035 for non-point supports.
- `cell_id` is assigned with the reference grid (point-in-cell; for polygons and pixels, the centroid cell plus an optional cell-overlap table).
- `depth_m` is positive downward, for in-situ water-column data.

### 7.3 Units
- Canonical units follow **CF conventions / UDUNITS** strings and are declared per variable in `config/ingestion/variables.yaml`.
- Conversions are implemented with **pint**. Each rule has a `conversion_rule_id` stored on the record, alongside `value_original` and `unit_original`.
- **Initial conversion rules** (to be extended per source):

| Rule ID | From | To (canonical) | Rule |
|---|---|---|---|
| `U-TEMP-K-C` | K | degC | −273.15 |
| `U-WS-KMH-MS` | km/h | m s-1 | ÷ 3.6 |
| `U-WS-KN-MS` | knot | m s-1 | × 0.514444 |
| `U-NO2-MOLM2` | molec cm-2 | mol m-2 | ÷ 6.02214076e19 |
| `U-S2-DN-REFL` | S2 L2A digital number | 1 (reflectance) | (DN + BOA_ADD_OFFSET) ÷ 10000. **The offset is −1000 for processing baseline ≥ 04.00 (from 2022‑01‑25), 0 before.** The baseline is read from product metadata, never assumed |
| `U-CHL-MGM3` | mg m-3 | ug L-1 | × 1 (identity, documented) |
| `U-VD-H-KM2` | EMODnet vessel density | h km-2 month-1 | identity; temporal support recorded in `time_start/end_utc` |

The Sentinel‑2 offset change falls inside the 2021–2025 window. Ignoring it would bias every reflectance-derived index after January 2022.

### 7.4 Names and types
- Variable names are `snake_case`, drawn from a **controlled registry** (`variables.yaml`). Where one exists, the registry entry maps to its CF standard name; each source maps its native names onto it.
- Types are fixed by the schema contract: `float64` measurements, `string` IDs, `int8` flags, tz-aware timestamps, `bool` indicators. No `object` dtypes in `standardised`.
- **Long (tidy) format** in `standardised`: one row per (record, variable). Raster products stay as COG or Zarr in `intermediate`; their cell-level reductions enter `standardised` in long format.

---

## 8. Common metadata schema

Four levels: **dataset** (catalog), **raw file**, **run**, **record**.

### 8.1 Dataset catalog: `manifests/catalog/<source_id>__<dataset_id>.yaml`

| Field | Req. | Description |
|---|---|---|
| `source_id`, `dataset_id` | M | registry IDs |
| `title`, `description` | M | human-readable |
| `provider`, `provider_url` | M | organisation and landing page |
| `license`, `citation`, `doi` | M / M / O | terms of use, recommended citation |
| `access` | M | method (`http`, `stac`, `ogc_wfs`, `erddap`, `gee`, `ftp`, `manual`), endpoint, auth env var names (never values) |
| `dataset_version`, `version_policy` | M | how versions are detected |
| `native_crs`, `native_spatial_resolution` | M | e.g. `EPSG:32634`, `10 m` |
| `native_temporal_resolution`, `time_zone` | M | e.g. `P5D` / `PT1H`, IANA zone |
| `spatial_extent`, `temporal_extent` | M | as delivered for this project |
| `natural_key` | M | fields that define `record_id` (§4.1) |
| `variables` | M | list of `{source_name, canonical_name, unit_original, canonical_unit, conversion_rule_id}` |
| `fill_values` | M | provider sentinel codes |
| `known_issues` | O | documented caveats, e.g. "S1 dark-water is a proxy, not oil" |
| `contact`, `last_reviewed` | O | maintenance |

### 8.2 Raw file sidecar and index: `<file>.meta.json` and `manifests/files/raw_file_index.parquet`

| Field | Type | Description |
|---|---|---|
| `raw_file_id` | string | `sha256:…` |
| `source_id`, `dataset_id`, `dataset_version` | string | |
| `original_filename`, `stored_path` | string | relative to `datastore/` |
| `source_url` | string | credential-redacted |
| `request` | json | method, query parameters, body hash |
| `http_status`, `etag`, `last_modified`, `content_type` | | from the response |
| `provider_checksum` | string | if published (`md5:…`, `sha256:…`) |
| `size_bytes` | int64 | |
| `acquired_at_utc` | timestamp | completion time |
| `acquisition_run_id` | string | run that downloaded it |
| `license` | string | copied from the catalog |
| `seen_events` | list | later re-encounters (time, URL) with identical bytes |

### 8.3 Run manifest: `manifests/runs/<run_id>.json`

| Field | Description |
|---|---|
| `run_id`, `fingerprint`, `status` | `success`, `failed`, `noop` or `partial` |
| `started_at_utc`, `finished_at_utc`, `duration_s` | |
| `stages` | which of `acquire`, `parse`, `clean`, `standardise`, `validate` ran |
| `command`, `host`, `user` | user is hashed, so it identifies without exposing the username |
| `code` | git commit, dirty flag, diff hash |
| `environment` | Python version, lock-file hash, key package versions |
| `config` | path and SHA‑256 of every config file used |
| `inputs` | `raw_file_id`s and reference-file hashes |
| `outputs` | per file: path, SHA‑256, rows, columns, schema hash |
| `counts` | per stage: rows in/out, excluded by reason, flagged by rule, nulls by `missing_reason` |
| `validation` | summary (pass/warn/fail counts) and the report path |
| `supersedes_run_id`, `noop_of_run_id` | lineage |
| `errors` | structured failures, e.g. failed downloads, with retry counts |

### 8.4 Record-level columns (every `standardised` table)

| Column | Type | Null? | Description |
|---|---|---|---|
| `record_id` | string | no | §4.1, unique within the run |
| `source_id`, `dataset_id`, `dataset_version` | string | no | |
| `run_id` | string | no | producing run |
| `raw_file_id` | string | no | provenance to bytes |
| `raw_record_ref` | string | no | locator within the raw file (row number, feature ID, band/pixel index, JSON path) |
| `time_start_utc`, `time_end_utc` | timestamp[UTC] | yes¹ | §7.1 |
| `time_original`, `tz_original`, `time_precision` | string | yes | §7.1 |
| `geometry` | WKB (EPSG:4326) | yes¹ | §7.2 |
| `lon`, `lat` | float64 | yes¹ | |
| `spatial_support`, `area_m2`, `native_crs` | string / float64 / string | | §7.2 |
| `cell_id`, `aoi_zone` | string / list[string] | yes | reference-grid cell; zones the record falls in |
| `depth_m` | float64 | yes | in-situ only |
| `variable` | string | no | canonical name |
| `value` | float64 | yes | canonical unit; null if missing or rejected |
| `unit` | string | no | canonical unit |
| `value_original`, `unit_original` | string | yes | as delivered (string keeps the exact representation) |
| `conversion_rule_id` | string | yes | §7.3 |
| `qc_flag` | int8 | no | §9.1 |
| `qc_reasons` | list[string] | no | rule IDs that fired (empty list if none) |
| `missing_reason` | string | yes | §6.4 |
| `detection_limit` | float64 | yes | |
| `processing_level` | string | no | e.g. `L2A`, `L3`, `in_situ_qc0` |
| `ingested_at_utc` | timestamp[UTC] | no | |

¹ Null only when the corresponding QC rule failed. The record is retained and flagged.

Source-specific extra columns (e.g. `tile_id`, `orbit_direction`, `station_id`, `ship_type`) are allowed with an `x_` prefix and declared in the source contract.

---

## 9. Data quality and validation rules

### 9.1 QC flag scheme
Aligned with the **IOOS QARTOD** primary flags, so the codes are a recognised standard rather than invented ones:

| `qc_flag` | Meaning | `value` |
|---|---|---|
| 1 | pass | kept |
| 2 | not evaluated | kept |
| 3 | suspect | kept |
| 4 | fail | nulled (original kept) |
| 9 | missing | null; `missing_reason` set |

The record's flag is the worst of all rules applied to it.

### 9.2 Severity and gating
- **error:** the run's output cannot be promoted to `current`, and the run status is `failed` or `partial`.
- **warning:** reported. Promotion is allowed, with the count recorded.
- **info:** statistics only.

Rules are **record-level** (they set flags) or **dataset-level** (they gate the run).

### 9.3 Rule catalogue (initial)

| ID | Level | Check | Outcome | Severity |
|---|---|---|---|---|
| **Integrity** ||||
| `I-001` | dataset | raw file SHA‑256 matches the file index | abort run | error |
| `I-002` | dataset | provider checksum matches (if published) | abort acquisition of that file | error |
| `I-003` | dataset | no write attempted to an existing run or raw path | abort | error |
| **Schema / contract** ||||
| `S-001` | dataset | the output conforms to the pandera contract (columns, dtypes, nullability, allowed values) | block promotion | error |
| `S-002` | dataset | `record_id` unique; `cell_id` agrees with geometry | block promotion | error |
| `S-003` | dataset | every `variable` and `unit` is in the registry | block promotion | error |
| **Geographic** ||||
| `G-001` | record | coordinates parse | fail, geometry null | — |
| `G-002` | record | lat ∈ [−90, 90], lon ∈ [−180, 180] | fail | — |
| `G-003` | record | not exactly (0, 0) | fail | — |
| `G-004` | record | swapped-axis heuristic | suspect (never auto-corrected) | — |
| `G-005` | record | inside the AOI polygon (+ buffer) | outside → suspect, `aoi_zone` empty | — |
| `G-006` | record | marine variable located at sea per the land/sea mask | on land → suspect (in-situ) or fail with `land_masked` (EO pixels) | — |
| `G-010` | dataset | share of records outside the AOI ≤ threshold (default 5%) | | warning |
| **Temporal** ||||
| `T-001` | record | timestamp parses | fail | — |
| `T-002` | record | within the 2021–2025 window | outside → suspect | — |
| `T-003` | record | not after `acquired_at_utc` | fail | — |
| `T-004` | record | `time_end_utc ≥ time_start_utc` | fail | — |
| `T-005` | record | local time not ambiguous or non-existent (daylight-saving switch) | suspect | — |
| `T-006` | record | time zone known | suspect | — |
| `T-010` | dataset | coverage report: expected vs present periods per zone; gaps listed | | info / warning |
| **Values** ||||
| `V-001` | record | fill or sentinel value | missing (9), `fill_value` | — |
| `V-002` | record | within the **physically possible** range (§9.4) | fail | — |
| `V-003` | record | within the **plausible regional** range (§9.4) | suspect | — |
| `V-004` | record | unit convertible to the canonical unit | fail | — |
| `V-010` | dataset | per-variable fail share ≤ threshold | | warning |
| **Duplicates** ||||
| `D-001` | record | exact duplicate | excluded (ledgered) | — |
| `D-002` | record | key duplicate with conflicting values | suspect (all kept) | — |
| `D-003` | record | near duplicate across sources | flagged cross-reference | — |
| **Provenance / completeness** ||||
| `P-001` | dataset | every record's `raw_file_id` resolves in the file index | block promotion | error |
| `P-002` | dataset | row conservation per stage: in = out + excluded | block promotion | error |
| `P-003` | dataset | every `conversion_rule_id` exists in `units.yaml` | block promotion | error |

### 9.4 Variable ranges (initial values, to be confirmed against literature and data)

| Variable (canonical) | Unit | Physically possible (fail outside) | Plausible here (suspect outside) |
|---|---|---|---|
| `sea_water_temperature` | degC | −2.5 – 40 | −1 – 26 |
| `sea_water_practical_salinity` | 1 (PSU) | 0 – 42 | 0 – 12 |
| `chlorophyll_a_concentration` | ug L-1 | 0 – 1000 | 0 – 150 |
| `secchi_depth` | m | 0 – 60 | 0 – 15 |
| `surface_reflectance_<band>` | 1 | −0.1 – 1.5 | 0 – 0.5 (water) |
| normalised-difference indices (NDWI, NDTI, NDCI, NDVI) | 1 | −1 – 1 | index-specific |
| `tropospheric_no2_column` | mol m-2 | −1e-3 – 1e-2 | −2e-4 – 1e-3 |
| `wind_speed_10m` | m s-1 | 0 – 75 | 0 – 35 |
| `vessel_density` | h km-2 month-1 | ≥ 0 | ≤ 99.9th percentile of the source |
| `sar_backscatter_vh` | dB | −50 – 10 | −35 – 0 |

**Negative tropospheric NO₂ columns are retrieval noise and physically meaningful in aggregate.** They MUST NOT be failed or clipped. Only values beyond the possible bounds fail.

### 9.5 Validation report
`validation/<run_id>/validation_report.{json,md}` contains, per rule: `rule_id`, `version`, `level`, `severity`, `n_checked`, `n_failed`, `share_failed`, `status`, and up to 20 example `record_id`s, with full failure samples in `failures/<rule_id>.parquet`. It also has a coverage section (records per zone × month × variable) and a schema snapshot.

---

## 10. Framework architecture

New package **`src/ingest/`**. The legacy `src/` modules are not imported or modified.

```
src/ingest/
├── core/
│   ├── ids.py          record_id, run_id, fingerprint, cell_id
│   ├── storage.py      immutable writes (tmp + atomic rename), path layout, read-only raw
│   ├── checksums.py    streaming SHA-256, provider checksum verification
│   ├── manifest.py     dataset catalog, raw file index, run manifests (pydantic models)
│   ├── runs.py         run lifecycle, no-op detection, current-pointer promotion
│   ├── config.py       load + hash configs; env-only secrets
│   └── logging.py      structured JSONL logging with redaction
├── reference/          AOI, grid, land/sea mask, tz table loaders (+ build scripts)
├── normalise/          time.py, space.py, units.py (pint), names.py
├── qc/                 rule registry, record rules, dataset rules, ledger, report writer
├── contracts/          pandera schemas: common + per-source extensions
├── adapters/
│   ├── base.py         SourceAdapter interface
│   └── <source_id>.py  one module per source (added in Phase 4)
└── cli.py              `python -m ingest run <source> [--dataset] [--stages] [--dry-run]`
```

**Adapter contract.** Each source implements only what is source-specific; the framework handles storage, IDs, manifests, QC and validation.

```python
class SourceAdapter(Protocol):
    source_id: str
    def discover(self, domain: Domain, window: TimeWindow) -> list[RemoteAsset]: ...   # what to fetch
    def fetch(self, asset: RemoteAsset, dest: WritableRawSlot) -> RawFileMeta: ...      # bytes only
    def parse(self, raw: RawFile) -> pa.Table: ...                                       # → intermediate
    def natural_key(self) -> list[str]: ...                                              # → record_id
    def source_rules(self) -> list[QcRule]: ...                                          # extra QC
    def to_standard(self, cleaned: pa.Table) -> pa.Table: ...                            # mappings via config
```

**New dependencies** (not currently installed): `pydantic` (metadata models), `pandera` (dataframe contracts), `pint` (units), `pytest` and `hypothesis` (tests). Plus a pinned lock file (`requirements.lock` or `uv.lock`). The legacy `requirements.txt` has no pins and omits `requests`.

---

## 11. Implementation plan

Each phase ends with a review gate. Nothing downloads real data before Phase 3, and only after approval then.

| Phase | Scope | Deliverables | Acceptance criteria |
|---|---|---|---|
| **0. Decisions and reference data** | resolve §12; build reference layers | `config/ingestion/domain.yaml`, `variables.yaml`, `units.yaml`, `qc_rules.yaml`; `reference/aoi_v1.gpkg`, `eea_grid_1km_v1.gpkg`, land/sea mask, `reference_index.json` | AOI zones reviewed on a map; grid IDs round-trip ID → geometry → ID for all cells; checksums recorded |
| **1. Core framework** | `core/`, CLI skeleton, lock file | storage, IDs, checksums, manifests, run lifecycle, logging, unit tests | writing to an existing run or raw path raises an error; identical inputs give an identical fingerprint; manifest validates against its pydantic model; ≥ 90% test coverage of `core/` |
| **2. Normalisation, QC and contracts** | `normalise/`, `qc/`, `contracts/` | rule registry with every §9.3 rule, cleaning ledger, validation report, common pandera contract | fixture tests cover each rule (pass and fail case); row conservation (`P-002`) holds on fixtures; DST edge cases for all three zones; S2 offset rule tested both sides of 2022‑01‑25 |
| **3. Pilot source end-to-end** | one adapter, on synthetic fixtures first, then a small real slice (one month, one zone) **after approval** | adapter, catalog YAML, first real run manifest and validation report | **idempotency test:** run twice → second run is `noop`, no new files, no new records; delete one standardised partition and rerun → regenerated byte-identical; all error-severity rules pass |
| **4. Remaining sources** | one adapter per PR, each with its catalog entry and contract extension | adapters + reports | same acceptance criteria as Phase 3 per source; cross-source `D-003` report |
| **5. Full acquisition 2021–2025** | scheduled, resumable acquisition across all sources | complete raw store, file index, coverage report | `T-010` coverage report reviewed; every raw file checksum-verified |
| **6. Curated layer design** *(separate document)* | grid × time panels, temporal aggregation, cross-source fusion, legacy comparison | design doc | out of scope here |

**Candidate pilot (decision §12):** a small, well-documented tabular source, e.g. ERA5 hourly wind for the AOI, or an in-situ monitoring dataset (SMHI SHARK or SYKE). Either exercises time zones, units, natural keys and QC without the size and complexity of Sentinel rasters.

**Candidate sources** to be confirmed separately; listed only to size the framework:
- Copernicus Sentinel‑2 L2A, Sentinel‑1 GRD and Sentinel‑5P
- EMODnet Human Activities vessel density
- HELCOM (maritime activity, ecological layers)
- ERA5 / ERA5‑Land
- Copernicus Marine Baltic products
- SMHI SHARK, SYKE and Åland in-situ monitoring
- a land/sea mask (high-resolution coastline)

---

## 12. Decisions needed before implementation

| # | Decision | Proposal |
|---|---|---|
| 1 | AOI boundaries and zone polygons | bounds in §2.1, refined on a map in Phase 0 |
| 2 | Reference grid resolution | EEA 1 km (EPSG:3035), aggregable to 5 km and 10 km |
| 3 | Data root location and large-file versioning | `datastore/` in the repo, large layers gitignored; DVC or an external store only if needed later |
| 4 | Canonical units for contested variables (e.g. NO₂ in mol m‑2 vs molec cm‑2) | mol m‑2 (SI, matches S5P L2 product) |
| 5 | Pilot source | ERA5 wind or one in-situ dataset |
| 6 | Long vs wide `standardised` format | long (tidy) for all tabular data; rasters as COG/Zarr in `intermediate` |
| 7 | QC thresholds in §9.4 | review against literature and the first real data |
| 8 | Land/sea mask source | a high-resolution coastline (e.g. OpenStreetMap water polygons or the national coastlines). Not Natural Earth 1:110 m, which is too coarse for the archipelagos |
