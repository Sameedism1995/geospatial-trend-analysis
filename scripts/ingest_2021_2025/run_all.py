"""Queue all (source, year) extraction jobs with bounded concurrency.

Skips jobs whose output parquet already exists (so the queue can be restarted safely).
Writes one log per job to <run-dir>/logs/ and a status table to <run-dir>/logs/jobs_status.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORDER = ("sentinel1", "sentinel2_water", "land_ndvi", "no2")  # longest first


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--max-parallel", type=int, default=8)
    p.add_argument("--sources", nargs="*", default=list(ORDER))
    p.add_argument("--years", nargs="*", type=int, default=list(range(2021, 2026)))
    a = p.parse_args()
    logs = a.run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    jobs = [(s, y) for s in ORDER if s in a.sources for y in a.years]
    status: dict[str, dict] = {}
    running: dict[tuple[str, int], tuple[subprocess.Popen, float]] = {}
    queue = [j for j in jobs if not (a.run_dir / "aux" / j[0] / f"{j[1]}.parquet").exists()]
    for j in jobs:
        if j not in queue:
            status[f"{j[0]}_{j[1]}"] = {"state": "skipped_exists"}

    def dump() -> None:
        (logs / "jobs_status.json").write_text(json.dumps(status, indent=2))

    while queue or running:
        while queue and len(running) < a.max_parallel:
            s, y = queue.pop(0)
            lf = (logs / f"{s}_{y}.log").open("a")
            cmd = [sys.executable, str(ROOT / "scripts/ingest_2021_2025/run_job.py"), "--source", s, "--year", str(y), "--run-dir", str(a.run_dir)]
            running[(s, y)] = (subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT), time.time())
            status[f"{s}_{y}"] = {"state": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
            print(f"START {s} {y}", flush=True)
            dump()
        time.sleep(15)
        for k, (proc, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            ok = rc == 0 and (a.run_dir / "aux" / k[0] / f"{k[1]}.parquet").exists()
            status[f"{k[0]}_{k[1]}"].update({"state": "ok" if ok else "failed", "returncode": rc, "elapsed_s": round(time.time() - t0)})
            print(f"{'DONE' if ok else 'FAIL'} {k[0]} {k[1]} rc={rc} {time.time() - t0:.0f}s", flush=True)
            del running[k]
            dump()
    n_fail = sum(v["state"] == "failed" for v in status.values())
    print(f"ALL_JOBS_FINISHED failed={n_fail}", flush=True)


if __name__ == "__main__":
    main()
