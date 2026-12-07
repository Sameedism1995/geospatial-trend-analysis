# Authoritative final run: archived 2026-11-19

**Read-only archive. Do not edit.** Integrity check, run from this folder:

```bash
shasum -a 256 -c SHA256SUMS
```

| Folder | Contents | Copied from |
|---|---|---|
| `run/` | Full snapshot of the authoritative run (2026-05-10, 315 cells × 51 weeks, live GEE extraction) | `full_refresh_20260510_102057/` |
| `upstream_inputs/` | Inputs the run was built from: master panel, raw API responses and logs, standardised EMODnet, HELCOM and Sentinel Hub records, EMODnet raster summary | `data/master_dataset.parquet`, `data/raw/`, `data/processed/{sentinel,emodnet,helcom}/`, `data/processed/emodnet_tiff_summary.csv` |
| `thesis_consumed/` | The exact files read by the thesis analysis scripts | `processed/features_ml_ready.parquet`, `processed/merged_dataset.parquet`, `outputs/processed/features_ml_ready_coastal_wind.parquet` |
| `lineage/` | Summary, validation, config and logs of the earlier runs that the thesis also depends on, or that independently reproduce this run | `final_run_stockholm_fixed_20260505_1356/` (incl. `logs/` from the run folder and from `logs/final_run_stockholm_fixed_20260505_1356/`), `full_fresh_20260509/` (incl. `logs/`) |
| `lineage/wrapper_logs/` | Outer wrapper logs of the 05‑09 and 05‑10 runs | `logs/full_pipeline_agent_20260509.log`, `logs/pipeline_full_refresh_20260510_102057.log` |

The original run folders were removed from the working tree on 2026-11-19 after this archive was verified. They remain recoverable from git history (commit `14eaa88`).

Selection evidence and the cleanup proposal are in `FINAL_RUN_ARCHIVE_REPORT.md` at the project root.

**Note:** `run/FINAL_RUN_SUMMARY.md` says "GEE auth NOT available … reused cached aux". That is incorrect. The pipeline log (`run/logs/full_pipeline.log`) shows `[EE] Initialization successful`, and all four GEE sources were re-extracted. The summary's probe used a different project setting from the extractors.
