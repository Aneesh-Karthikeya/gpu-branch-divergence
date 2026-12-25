"""Validate benchmark CSVs in results/raw.

Checks, for every row:
  1. correctness  - every executed method reports zero pixel mismatches against the CPU reference
  2. timing sanity - executed methods have positive, finite median times
  3. phase sum    - batch total ~= classify + sort + process (they are measured from the same events)
  4. adaptive     - the recorded choice follows the rule (paths_per_warp - 1) * work > T,
                    and adaptive_ms equals the time of the method it chose
  5. predictors   - entropy and mixed-warp fraction lie in [0, 1], paths per warp in [1, 3]
Exit code 0 = all checks pass.
"""
import math
import sys
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"
REQUIRED = ["work", "direct_ms", "batch_ms", "classify_ms", "sort_ms", "process_ms", "adaptive_ms",
            "adaptive_choice", "adaptive_threshold", "direct_mismatches", "batch_mismatches",
            "adaptive_mismatches", "entropy", "warp_mixed_fraction", "paths_per_warp"]


def check_row(r) -> list[str]:
    errors = []
    for m in ("direct", "batch", "adaptive"):
        bad = r[f"{m}_mismatches"]
        if bad > 0:
            errors.append(f"{m}: {int(bad)} mismatching pixels")
        if bad >= 0 and not (r[f"{m}_ms"] > 0 and math.isfinite(r[f"{m}_ms"])):
            errors.append(f"{m}: invalid time {r[f'{m}_ms']}")
    if r["batch_ms"] > 0:
        phases = r["classify_ms"] + r["sort_ms"] + r["process_ms"]
        # Medians of the parts need not add up to the median of the total, and sub-0.1 ms runs are
        # dominated by launch jitter: allow max(10 %, 20 us).
        if abs(phases - r["batch_ms"]) > max(0.10 * r["batch_ms"], 0.020):
            errors.append(f"batch phases sum {phases:.4f} ms vs total {r['batch_ms']:.4f} ms")
    if r["adaptive_choice"] in ("direct", "batch"):
        # The executable decides from a smaller 256-warp probe, so allow a near-threshold disagreement.
        score = (r["paths_per_warp"] - 1) * r["work"]
        expected = "batch" if score > r["adaptive_threshold"] else "direct"
        if expected != r["adaptive_choice"] and abs(score - r["adaptive_threshold"]) > 0.05 * r["work"] + 1e-9:
            errors.append(f"adaptive chose {r['adaptive_choice']} but rule gives {expected} (score {score:.2f})")
        chosen = r[f"{r['adaptive_choice']}_ms"]
        if chosen > 0 and abs(r["adaptive_ms"] - chosen) > 1e-6 + 1e-6 * chosen:
            errors.append("adaptive_ms differs from the chosen method's time")
    for col in ("entropy", "warp_mixed_fraction"):
        if not 0 <= r[col] <= 1:
            errors.append(f"{col}={r[col]} outside [0, 1]")
    if not 1 <= r["paths_per_warp"] <= 3:
        errors.append(f"paths_per_warp={r['paths_per_warp']} outside [1, 3]")
    return errors


def main() -> int:
    files = sorted(RAW.glob("*.csv"))
    if not files:
        print("FAIL: no benchmark CSV files. Run coa_divergence.exe or run_all.ps1 first.")
        return 1
    failed = rows = 0
    for file in files:
        df = pd.read_csv(file)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            print(f"FAIL {file.name}: old or incomplete schema, missing {missing}. Re-run the benchmark.")
            failed += 1
            continue
        for _, r in df.iterrows():
            rows += 1
            for e in check_row(r):
                print(f"FAIL {file.name}: {e}")
                failed += 1
    if failed:
        print(f"\n{failed} problem(s) found in {len(files)} file(s).")
        return 1
    print(f"PASS: {rows} benchmark rows in {len(files)} files - zero mismatches, consistent timings and decisions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
