# Final Run Archive Report

**Purpose:** identify the authoritative final run, preserve it, and propose a cleanup in preparation for the research redevelopment described in `CURRENT_DATA_INGESTION_AUDIT.md`.
**Date:** 2026-11-19 · **Repo commit:** `14eaa88`

**Status:** **approved and executed on 2026-11-19.** See §8 for what was done and where execution departed from the proposal. Sections 1–7 are the original proposal, kept as written.

---

## 1. Selected run

> **`full_refresh_20260510_102057`**, archived as `archive/AUTHORITATIVE_FINAL_RUN_20260510/run/`
>
> 315 grid cells × 51 weeks (2023) = 16,065 rows · `features_ml_ready.parquet` 16,065 × 46 · generated 2026‑05‑10 20:00 +0500 · pipeline status **ok** · science gate **passed**

Its archive includes three dependencies that live outside the run folder:
- the inputs it was built from (`upstream_inputs/`)
- the exact parquet files the thesis scripts read (`thesis_consumed/`)
- the earlier Stockholm-expanded run's validation and configuration, which part of the thesis still depends on (`lineage/`)

---

## 2. Candidates compared

| Run | Generated | Rows × cols | Cells | GEE extraction | S1 oil proxy non-null | Hubs | Status |
|---|---|---|---|---|---|---|---|
| `final_run/` | 2026‑05‑05 13:32 | 16,065 × 46 | 315 | live | **0%** (S1 defect) | 3 | superseded |
| `final_run_cleaned/` | after 05‑05 | derived | 315 | none (post-processing of `final_run`) | 0% | 3 | conclusions invalidated by later S1 fix |
| `final_run_repaired_sources/` | after 05‑05 | derived, 18 cols | 315 | none (GEE unavailable) | excluded | 3 | conclusions invalidated |
| `final_run_stockholm_fixed_20260505_1356/` | 2026‑05‑05 23:04 | 42,738 × 46 | 838 | live | 98.0% | 3 | valid, but vessel density **71.5% missing** |
| `full_fresh_20260509/` | 2026‑05‑09 21:57 | 16,065 × 46 | 315 | live | 94.6% | 4 | valid, **identical content** to 05‑10 |
| **`full_refresh_20260510_102057/`** | **2026‑05‑10 20:00** | **16,065 × 46** | **315** | **live** | **94.6%** | **4** | **selected** |
| root `processed/features_ml_ready.parquet` | 2026‑05‑30 (1‑min re-run, cache reuse) | 16,065 × 46 | 315 | reused 05‑10 cache | 94.6% | 4 | **identical content** to 05‑10 |

Every run has full temporal coverage (51 of 51 weeks) and no duplicate (grid, week) keys. Note that the archived run's validation summary still reports 24 columns above 30% missing and 22 correlation pairs at |r| ≥ 0.98.

---

## 3. Evidence for the selection

1. **It's the latest complete run with a live extraction.** The run summaries for 05‑09 and 05‑10 say "GEE auth NOT available … reused cached aux". **That statement is wrong.** The pre-flight probe reads `GOOGLE_CLOUD_PROJECT`/`EE_PROJECT`, while the extractors use the project hard-coded in `src/utils/ee_init.py`. The logs show:
   - `[CACHE WIPE] removed 13 auxiliary/intermediate artefacts`
   - then `[EE] Initialization successful`
   - then each of the four sources re-extracted: S1 98.65%, NO₂ 94.95%, S2 water 27.85%, land NDVI 41.38% non-null.
2. **Two independent extractions gave the same result.** The 05‑09 and 05‑10 runs each wiped the cache and re-extracted from Earth Engine. Their `features_ml_ready.parquet` files are **identical in content across all 46 columns** after sorting by key; only the bytes differ, through parquet metadata. No other run has been reproduced like this.
3. **It is what the thesis analyses read.** Its content is identical to the root `processed/features_ml_ready.parquet`, which is the input for `scripts/fix_rq_evidence_pipeline.py`, `scripts/run_sensitivity_analysis.py` and `scripts/generate_final_thesis_figure_bundle.py`, and is the dataset named in `outputs/thesis_strengthening/thesis_strengthening_report.md`. The root `data/aux/*.parquet` and `data/modeling_dataset.parquet` files are **byte-identical** to this run's copies.
4. **It doesn't have the defects of the earlier runs.**
   - `final_run`: S1 oil proxy 100% NaN.
   - `final_run_cleaned` and `final_run_repaired_sources`: built on that defective layer and declared oil "unusable", a conclusion the later S1 fix invalidated.
   - `stockholm_fixed`: 71.5% missing vessel density, because the 523 added cells have no EMODnet sample.
5. **Its documentation is complete.** It has a config snapshot (`config/`, `requirements.txt`), the full log, 12 validation reports (including the passed `human_impact_integrity_report.json` science gate) and 4 hubs including Stockholm.

### Caveat: the thesis relies on two dataset bases
`outputs/processed/features_ml_ready_coastal_wind.parquet` (42,738 × 66) is the **Stockholm-expanded** run's `features_ml_ready.parquet` plus 20 wind and coast-geometry columns. All 46 base columns are verified identical. It is read by:
- `src/analysis/run_final_thesis_turku_mariehamn.py` (→ `outputs/final_run_turku_mariehamn_thesis/`)
- `src/analysis/run_portwise_coastal_exposure.py`
- `scripts/generate_final_thesis_figure_bundle.py`

The archive therefore also keeps:
- the wind-enriched file (`thesis_consumed/`)
- the Stockholm base parquet. It is already inside the selected run at `run/processed/final_run_stockholm_fixed_20260505_1356/features_ml_ready.parquet`, sha256 `505cda67…`, byte-identical to the original.
- that run's validation, summary and config (`lineage/`).

For the redevelopment, the 315-cell panel and the 838-cell panel should be **reconciled into one grid**.

### Known issues carried into the archive (unchanged, see the audit)
126 of the 315 cells lie outside the area of interest; Sentinel Hub grid IDs collide; the S2 water indices have no water mask; vessel density is annual; the S1 "probability" is a p20 darkness quantile.

---

## 4. What was archived

`archive/AUTHORITATIVE_FINAL_RUN_20260510/`, permissions `a-w` (verified: writing to it returns *Permission denied*).

| Folder | Files | Size | Source |
|---|---|---|---|
| `run/` | 662 | 115 MB | `full_refresh_20260510_102057/` (complete copy) |
| `upstream_inputs/` | 86 | 12 MB | `data/master_dataset.parquet`, `data/raw/` (API responses, `_logs/` manifests, call log), `data/processed/{sentinel,emodnet,helcom}/`, `data/processed/emodnet_tiff_summary.csv` |
| `thesis_consumed/` | 3 | 7.8 MB | `processed/features_ml_ready.parquet`, `processed/merged_dataset.parquet`, `outputs/processed/features_ml_ready_coastal_wind.parquet` |
| `lineage/` | 30 | 0.9 MB | `final_run_stockholm_fixed_20260505_1356/{FINAL_RUN_SUMMARY.md,validation/,config_snapshot/}`, `full_fresh_20260509/{FINAL_RUN_SUMMARY.md,validation/}` |
| `ARCHIVE_README.md`, `SHA256SUMS` | 2 | | written for the archive |

**Checksums:** `SHA256SUMS` lists all 781 other files; the manifest's own hash is `4a73bcfe8caff1b6cf25ed49a48eaf7eb8a833e4814f0a7ec490050e6e81460c`. To verify, run `cd archive/AUTHORITATIVE_FINAL_RUN_20260510 && shasum -a 256 -c SHA256SUMS`.

**Key file hashes:**

| File | SHA-256 |
|---|---|
| `run/processed/features_ml_ready.parquet` | `68d8493957f1f814c372279c53b5787ceec23143c76cde3e88b36b7b679b1b6d` |
| `run/processed/merged_dataset.parquet` | `1c8b5d15ecdbf161805f16f40d07b2a6393d91162394176adafdf5c68bc940ec` |
| `run/data/modeling_dataset.parquet` | `f0d5eae238e613d9b63378cc60d35dd859a6abd984de8b082833511ca0983997` |
| `run/data/aux/no2_grid_week.parquet` | `7018a7b75e176e5a896638f24a5d13e4118678d3619673069f2aae3b727ff5f2` |
| `run/data/aux/sentinel1_oil_slicks.parquet` | `d60bcd10f86ed10c5d67b698d8ecdb07ae668f7e4f18033ab31705bcf5547e66` |
| `run/data/aux/sentinel2_water_quality.parquet` | `7ef667031666373a69d691274960bd5bc7b6374d19a8e21d2e6ced2f15aa658e` |
| `run/data/aux/sentinel2_land_metrics.parquet` | `8b12c62962f24b65229d6e49d98cd45b842ba49c70f6b4ee2eac2abb4025499c` |
| `run/processed/final_run_stockholm_fixed_20260505_1356/features_ml_ready.parquet` | `505cda6708f5f482be9ecbe3db0c360a03a48c72c8d1a03eb05ee966ddf5d022` |
| `thesis_consumed/processed/features_ml_ready.parquet` | `bdbe676c29ab075737ac7353768ff8e8df2605edcdcba8fd746444261508ee3a` |
| `thesis_consumed/outputs/processed/features_ml_ready_coastal_wind.parquet` | `25a1e68e60636371d25c78b565aaf0c50c657ee107170d87c15898d59ab2eb78` |
| `upstream_inputs/data/master_dataset.parquet` | `53030640eed32e658988a829276b7aac6451e79a3645c4b22d98425d2a96c47b` |

**Not archivable:** the raw EMODnet vessel-density GeoTIFFs (`data/downloads/`) are not in this checkout. `upstream_inputs/data/processed/emodnet_tiff_summary.csv` is the only record of them.

**Git:** `archive/` is untracked. Every file in it is under 100 MB, so it can be committed if you want, or added to `.gitignore`. I haven't done either.

---

## 5. Proposed cleanup (awaiting approval; nothing removed yet)

### 5a. Prerequisite: repoint hard-coded paths before removing anything
These scripts read run folders that §5b proposes to remove. They need to be repointed to the archive, or the removal deferred:

| Script | Hard-coded path |
|---|---|
| `src/analysis/run_coastal_wind_transport.py`, `run_land_pollution_drivers_wind.py`, `run_final_coastal_shipping_impact.py`, `no2_oil_slick_stratified.py`, `traffic_top10_bottom10_compare.py` | `final_run_stockholm_fixed_20260505_1356/processed/features_ml_ready.parquet` |
| `src/validation/final_dataset_validation.py`, `final_data_anomaly_audit_and_fix.py`, `src/fixes/audit_or_replace_vessel_and_oil_sources.py` | `final_run/…`, `final_run_cleaned/`, `final_run_repaired_sources/` |
| `src/run_final_pipeline.py`, `src/run_final_pipeline_stockholm_fixed.py` | write to `final_run/` (will recreate it when run) |

### 5b. Obsolete or duplicate run directories (≈ 349 MB)

| Path | Size | Reason |
|---|---|---|
| `full_refresh_20260510_102057/` | 115 MB | now fully preserved in the archive (verified identical) |
| `full_fresh_20260509/` | 116 MB | content-identical duplicate of the selected run; its summary and validation are kept in `lineage/` |
| `final_run_stockholm_fixed_20260505_1356/` | 71 MB | its features parquet is byte-identical inside the archive; summary, validation and config are kept in `lineage/`. Its logs (below) are not archived |
| `final_run/` | 26 MB | superseded; S1 layer is 100% NaN |
| `final_run_cleaned/` | 4.0 MB | derived from the defective `final_run`; thesis rules there are outdated |
| `final_run_repaired_sources/` | 2.4 MB | derived from the defective `final_run`; oil conclusion invalidated |

Optional: first copy the two Markdown reports (`VALIDATION_AND_FIX_REPORT.md`, `REPAIRED_SOURCE_REPORT.md`) to `docs/history/`, because they record earlier decisions.

### 5c. Duplicate nested copies under `processed/` (≈ 17 MB)

| Path | Size | Reason |
|---|---|---|
| `processed/final_run_stockholm_fixed_20260505_1356/` | 12 MB | byte-identical to the archived copy (sha `505cda67…`, `b9dc13e4…`) |
| `processed/run_stockholm_grid_expanded/` | 5.2 MB | byte-identical to the archived copy (sha `4fe32fb4…`); **in use by `src/analysis/expand_grid_for_stockholm.py`**, so remove only after repointing |

### 5d. Logs (≈ 47 MB)

| Path | Size | Reason |
|---|---|---|
| `logs/final_run_stockholm_fixed_20260505_1356/full_pipeline.log`, `pipeline_run.log` | ~15 MB | byte-identical to the run directory's copies |
| `logs/final_run_stockholm_fixed_20260505_1356/inner_pipeline_stdout.log`, `run_final_pipeline_stockholm_fixed.log` | ~19 MB | **unique.** Only record of the Stockholm extraction's stdout; archive to `lineage/` before removing |
| `logs/full_pipeline_agent_20260509.log`, `logs/pipeline_full_refresh_20260510_102057.log` | 15 MB | outer-wrapper logs, not byte-identical to the run copies; recommend moving into the archive rather than deleting |
| `logs/pipeline_run.log`, `logs/full_pipeline_run_20260530_175752.log` | 0.35 MB | keep (history of 05‑02 to 05‑04 and the 05‑30 re-run) |

### 5e. Stale or legacy datasets (< 4 MB)

| Path | Reason |
|---|---|
| `data/intermediate/` (5 parquets) | regenerated every run; `sentinel2_water_quality.parquet` here no longer matches `data/aux` |
| `data/modeling_dataset_human_impact.parquet` | stale: NO₂, S1 and urban columns are 100% NaN |
| `data/processed/master_dataset.csv`, `master_dataset_enriched.csv`, `cleaned_merged_dataset.csv` | 10–11-row legacy outputs of `eda_pipeline.py` / `thesis_analysis_pipeline.py`, unrelated to the panel |
| `data/sample_water_quality.csv` | synthetic Karachi sample used only by the legacy notebook |
| `data/raw/sentinel_test/` | smoke-test artefacts (also preserved in the archive) |
| `data/predictions.parquet`, `data/model_results.json`, `data/run_summary.json`, `data/distance_decay_summary.csv`, `data/event_regime_summary.csv` | outputs of earlier modelling steps; **keep for now**, then re-evaluate once the redevelopment produces replacements |

### 5f. Regenerable outputs and caches (≈ 17 MB)

| Path | Size | Proposal |
|---|---|---|
| `outputs/preprocessing_diagnostics/` | 12 MB | regenerated each run; duplicated under `run/outputs/visualizations/` |
| `outputs/previews/` | 1.8 MB | regenerated each run; duplicated in the archive |
| `data/visualizations/` | 3.0 MB | legacy plots |
| `dashboard/__pycache__/` | small | byte-code (already gitignored) |
| `data/aux/natural_earth_coast_cache/`, `processed/basemap_cache/` | 0.35 MB | **keep.** Caches that avoid network fetches |

---

## 6. Must be preserved (not touched by any proposal)

- **Source code:** `src/`, `scripts/`, `dashboard/` (except `__pycache__`), `notebooks/`, `.github/`
- **Configuration:** `config/`, `requirements.txt`, `.gitignore`, `.gitattributes`, `dashboard/sources_local.py*`
- **Thesis and documentation:**
  - `outputs/thesis_strengthening/Thesis_Final_Draft_revised.docx` (the thesis draft)
  - `outputs/thesis/`, `thesis_notes/`, `docs/`
  - `README.md`, `PROJECT_DESCRIPTION_AND_CLAUDE_PROMPT.md`
  - `data_exploration_1.txt`, `eda_3.txt` (supervisor EDA write-ups)
  - `CURRENT_DATA_INGESTION_AUDIT.md`, this report
- **Thesis results:** `outputs/final_run_turku_mariehamn_thesis/`, `outputs/final_thesis_figures/`, `outputs/final_figures/`, `outputs/thesis_figures/`, `outputs/5_2_to_5_10/`, `outputs/rq_evidence_fix/`, `outputs/rq_alignment_audit/`, `outputs/rq3_strengthening/`, `outputs/sensitivity_analysis/`, `outputs/ml_cv_results/`, `outputs/modeling/`, `outputs/thesis_analysis/`, `outputs/thesis_land_exposure*/`, `outputs/presentation_graphs/`, `outputs/reports/`, `outputs/figures/`, `outputs/visualizations/`, `outputs/eda/`, `outputs/plots/`, `outputs/processed/`
- **Reference and working data:** `data/aux/baltic_ports.csv`, `data/aux/*` (byte-identical to the archive and read by scripts), `data/master_dataset.parquet`, `data/modeling_dataset.parquet`, `data/raw/` (API provenance logs), `data/processed/{sentinel,emodnet,helcom}/`, `data/processed/emodnet_tiff_summary.csv`, `data/validation/`, `processed/features_ml_ready.parquet`, `processed/merged_dataset.parquet`
- **The archive:** `archive/AUTHORITATIVE_FINAL_RUN_20260510/`

**Estimated space recovered if everything in §5b–5f is approved:** ≈ 420 MB, of which ≈ 349 MB is the run directories.

---

## 7. Decisions needed

1. Approve **`full_refresh_20260510_102057`** as the authoritative run, with the Stockholm-expanded panel kept as a lineage dependency.
2. Approve repointing the 10 scripts in §5a to the archive paths, or defer removing the folders they use.
3. Approve each cleanup group (§5b to §5f) separately. I recommend this order: 5d unique logs → archive, then 5b, 5c, 5e, 5f.
4. Decide whether to commit `archive/` to git or add it to `.gitignore`.
5. Fix the misleading "GEE auth NOT available" wording in the archived run summaries? The archive is read-only, so this note in the report serves as the correction unless you prefer otherwise.

---

## 8. Execution record (2026-11-19)

**Approved:**
- `full_refresh_20260510_102057` as the authoritative run
- repointing the scripts
- cleanup groups §5b–5f

### 8a. Archive (final state)
- **Location:** `archive/AUTHORITATIVE_FINAL_RUN_20260510/`, read-only, **790 files, 190 MB**. `shasum -a 256 -c SHA256SUMS` passes.
- **Manifest hash:** the `SHA256SUMS` hash is now `7d10ce36b0f98e0d46ce4ca1e5a887833bfaa0dc1e364899cb98407c1c94cb83`. This replaces the hash in §4, because files were added.
- **Added after the §4 snapshot**, each byte-compared against its source before the source was deleted:
  - `lineage/final_run_stockholm_fixed_20260505_1356/logs/`: `full_pipeline.log`, `pipeline_run.log`, `inner_pipeline_stdout.log`, `run_final_pipeline_stockholm_fixed.log`
  - `lineage/full_fresh_20260509/logs/`: `full_pipeline.log`, `pipeline_run.log`
  - `lineage/wrapper_logs/`: `full_pipeline_agent_20260509.log`, `pipeline_full_refresh_20260510_102057.log`
- `docs/history/` holds copies of the two reports from `final_run_cleaned/` and `final_run_repaired_sources/`.

### 8b. Scripts repointed (12 files; all compile, all new default paths exist)

| Script | Old default | New default |
|---|---|---|
| `src/analysis/run_coastal_wind_transport.py`, `run_land_pollution_drivers_wind.py`, `run_final_coastal_shipping_impact.py`, `no2_oil_slick_stratified.py`, `run_nearest_land_ndvi_linkage.py`, `run_research_radar_coastal_pipeline.py`, `run_season_aware_coastal_impact.py`, `traffic_top10_bottom10_compare.py` (docstring) | `final_run_stockholm_fixed_20260505_1356/processed/features_ml_ready.parquet` | `archive/AUTHORITATIVE_FINAL_RUN_20260510/run/processed/final_run_stockholm_fixed_20260505_1356/features_ml_ready.parquet` (byte-identical) |
| `src/analysis/run_final_coastal_shipping_impact.py` (fallback) | `processed/final_run_stockholm_fixed_20260505_1356/…` | `processed/features_ml_ready.parquet` |
| `src/validation/final_data_anomaly_audit_and_fix.py`, `src/fixes/audit_or_replace_vessel_and_oil_sources.py` | `final_run/processed/features_ml_ready.parquet` (defective run) | `archive/…/run/processed/features_ml_ready.parquet` |
| `src/run_final_pipeline_stockholm_fixed.py` | `processed/run_stockholm_grid_expanded/…` | same working path if regenerated, otherwise falls back to `archive/…/run/processed/run_stockholm_grid_expanded/…` |
| `scripts/build_chapter_5_1_dataset_characteristics.py` | counts PNGs in `outputs/preprocessing_diagnostics/` | same, falling back to the archived run's diagnostics (283 PNGs, the same count) |

**Output locations were not changed.** `src/run_final_pipeline.py` still writes to `final_run/`, the two validation and fix scripts still write `final_run_cleaned/` and `final_run_repaired_sources/`, and `expand_grid_for_stockholm.py` still writes `processed/run_stockholm_grid_expanded/`. Running any of them will recreate those folders.

### 8c. Removed (21 paths, 417 MB, 2,013 git-tracked files; all recoverable with `git checkout 14eaa88 -- <path>`)
- **§5b:** `full_refresh_20260510_102057/`, `full_fresh_20260509/`, `final_run_stockholm_fixed_20260505_1356/`, `final_run/`, `final_run_cleaned/`, `final_run_repaired_sources/`
- **§5c:** `processed/final_run_stockholm_fixed_20260505_1356/`, `processed/run_stockholm_grid_expanded/`
- **§5d:** `logs/final_run_stockholm_fixed_20260505_1356/`, `logs/full_pipeline_agent_20260509.log`, `logs/pipeline_full_refresh_20260510_102057.log` (all archived first)
- **§5e:** `data/intermediate/`, `data/processed/{master_dataset.csv, master_dataset_enriched.csv, cleaned_merged_dataset.csv}`, `data/sample_water_quality.csv`, `data/raw/sentinel_test/` (archived)
- **§5f:** `outputs/preprocessing_diagnostics/`, `outputs/previews/`, `data/visualizations/`, `dashboard/__pycache__/`

### 8d. Departures from the proposal
1. **Kept `data/modeling_dataset_human_impact.parquet`** (§5e had proposed removing it). The report's "stale" label was incomplete. The file is a live input:
   - `src/validation/validate_aux_layers.py` prefers it as the context panel for the science gate.
   - `hub_strategy_turku_naantali_mariehamn_stockholm.py`, `expand_grid_for_stockholm.py` and `run_final_pipeline_stockholm_fixed.py` read their `sentinel_*_t` columns from it.

   It is not in the archive either. It still has 100% NaN NO₂ and S1 columns (audit §10.9).
2. **Repointed 3 more scripts than §5a listed**: `run_nearest_land_ndvi_linkage.py`, `run_research_radar_coastal_pipeline.py` and `run_season_aware_coastal_impact.py` also read the Stockholm run folder. A further two were added for paths removed in §5c and §5f: `run_final_pipeline_stockholm_fixed.py` and `build_chapter_5_1_dataset_characteristics.py`.
3. **Archived more logs than proposed.** The Stockholm run's `full_pipeline.log` and `pipeline_run.log` existed only inside folders scheduled for removal, so they and the `full_fresh` logs were archived first (§8a).

### 8e. Post-cleanup checks
- Archive checksums pass.
- `processed/features_ml_ready.parquet`, `outputs/processed/features_ml_ready_coastal_wind.parquet`, `data/modeling_dataset.parquet` and `data/aux/*` are byte-identical to their archived copies.
- All 8 dashboard data sources resolve, and the dashboard still responds (HTTP 200).

### 8f. Known consequences and open items
- `notebooks/01_data_loading_and_eda.ipynb`, `src/eda_pipeline.py`, the `README.md` "sample dataset" note and the default input of `src/thesis_analysis_pipeline.py` relied on the removed synthetic CSVs. These legacy entry points no longer run without `--input`.
- Not yet decided: whether to commit `archive/` to git or add it to `.gitignore`. The working-tree deletions and script edits are uncommitted.
