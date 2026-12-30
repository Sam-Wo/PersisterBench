# SPDX-License-Identifier: Apache-2.0
"""Compute paired Wilcoxon tests, BH-FDR q-values, cohort-clustered means, and null-calibrated
excess persister recall across the 21 PersisterBench `.parquet` condition leaderboards.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from persister_bench.statistics import (
    compute_cohort_clustered_macro_summary,
    compute_paired_benchmark_statistics,
)


def _discover_condition_parquets(lb_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted(lb_dir.glob("tier*.parquet")):
        out[p.stem] = p
    if not out:
        raise FileNotFoundError(f"No tier*.parquet condition files found in {lb_dir}.")
    return out


def run_stats_export(lb_dir: Path, out_prefix: str) -> Path:
    cond_map = _discover_condition_parquets(lb_dir)
    paired_df = compute_paired_benchmark_statistics(cond_map)
    cohort_macro_df = compute_cohort_clustered_macro_summary(cond_map)

    js_out = lb_dir / f"{out_prefix}_paired_statistics.json"
    payload = {
        "n_conditions": len(cond_map),
        "conditions": sorted(cond_map.keys()),
        "cohort_clustered_macro_summary": cohort_macro_df.to_dicts(),
        "paired_comparisons": paired_df.to_dicts(),
    }
    js_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {js_out} ({paired_df.height} paired comparison rows)")
    return js_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute PersisterBench paired statistics.")
    parser.add_argument(
        "--apache2-dir",
        type=Path,
        default=Path("reports/leaderboards"),
    )
    parser.add_argument(
        "--arc-appendix-dir",
        type=Path,
        default=Path("reports/academic_appendix_arc_state/leaderboards"),
    )
    args = parser.parse_args()

    run_stats_export(args.apache2_dir, "m4")
    if args.arc_appendix_dir.exists() and list(args.arc_appendix_dir.glob("tier*.parquet")):
        run_stats_export(args.arc_appendix_dir, "arc_state_appendix")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
