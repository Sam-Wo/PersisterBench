# SPDX-License-Identifier: Apache-2.0
"""CLI orchestrator for PersisterBench mandatory-baseline & external-runner leaderboards.

Reads `.h5ad` metadata in `backed='r'` mode before materializing only the requested
train/test cell slices (AGENTS.md Rule 1), evaluates the 3 mandatory baselines alongside
optional external `.npy` / `.h5ad` predictions (AGENTS.md Rules 2 & 3), writes a
schema-validated `.parquet` leaderboard, and prints a DuckDB/Polars summary table.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import anndata as ad
import polars as pl

from persister_bench.benchmark import (
    MANDATORY_BASELINE_NAMES,
    run_condition_benchmark,
    summarize_leaderboard_wide,
)
from persister_bench.schema import validate_leaderboard_parquet


def _parse_train_lines(raw_tokens: Sequence[str]) -> list[str]:
    """Flatten comma-separated and space-separated `--train-lines` arguments."""
    lines: list[str] = []
    for tok in raw_tokens:
        for part in tok.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in lines:
                lines.append(cleaned)
    if not lines:
        raise ValueError("--train-lines must specify at least 1 patient_or_line_id.")
    return lines


def _parse_pred_mappings(raw_specs: Sequence[str] | None) -> dict[str, Path]:
    """Parse `--pred-npy MODEL=PATH` arguments into `{model_name: Path}`."""
    if not raw_specs:
        return {}
    out: dict[str, Path] = {}
    for spec in raw_specs:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --pred-npy specification {spec!r}; expected 'MODEL_NAME=PATH'."
            )
        model_name, raw_path = spec.split("=", 1)
        model_name = model_name.strip()
        raw_path = raw_path.strip()
        if not model_name or not raw_path:
            raise ValueError(
                f"Invalid --pred-npy specification {spec!r}; both MODEL and PATH must be non-empty."
            )
        if model_name in out:
            raise ValueError(f"Duplicate external model name {model_name!r} in --pred-npy.")
        out[model_name] = Path(raw_path)
    return out


def _load_backed_split_slices(
    h5ad_path: Path,
    *,
    train_lines: Sequence[str],
    test_control_sample: str,
    test_treated_sample: str,
) -> tuple[ad.AnnData, ad.AnnData, ad.AnnData]:
    """Inspect `.obs` in `backed='r'` mode and materialize only the requested split slices."""
    if not h5ad_path.exists():
        raise FileNotFoundError(f"Input .h5ad file does not exist: {h5ad_path}")

    backed = ad.read_h5ad(h5ad_path, backed="r")
    try:
        obs = backed.obs
        for required_col in ("patient_or_line_id", "sample_id"):
            if required_col not in obs.columns:
                raise KeyError(f"Input .h5ad .obs is missing required column {required_col!r}.")

        pids = obs["patient_or_line_id"].astype(str)
        sids = obs["sample_id"].astype(str)

        train_mask = pids.isin(list(train_lines)).to_numpy(dtype=bool)
        ctrl_mask = (sids == test_control_sample).to_numpy(dtype=bool)
        trt_mask = (sids == test_treated_sample).to_numpy(dtype=bool)

        if not bool(train_mask.any()):
            raise ValueError(
                f"No cells found in {h5ad_path} matching --train-lines={list(train_lines)!r}."
            )
        if not bool(ctrl_mask.any()):
            raise ValueError(
                f"No cells found in {h5ad_path} matching "
                f"--test-control-sample={test_control_sample!r}."
            )
        if not bool(trt_mask.any()):
            raise ValueError(
                f"No cells found in {h5ad_path} matching "
                f"--test-treated-sample={test_treated_sample!r}."
            )

        train_adata = backed[train_mask, :].to_memory()
        test_control_adata = backed[ctrl_mask, :].to_memory()
        test_treated_adata = backed[trt_mask, :].to_memory()
    finally:
        if backed.isbacked:
            backed.file.close()

    return train_adata, test_control_adata, test_treated_adata


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `scripts/run_benchmark.py`."""
    parser = argparse.ArgumentParser(
        description=(
            "Run PersisterBench mandatory baselines + external model artifacts and write "
            "a schema-validated .parquet leaderboard."
        )
    )
    parser.add_argument(
        "--h5ad",
        type=Path,
        required=True,
        help="Path to canonical schema-validated .h5ad dataset.",
    )
    parser.add_argument(
        "--train-lines",
        nargs="+",
        required=True,
        help="Training patient_or_line_id value(s) (space- or comma-separated, e.g. A549).",
    )
    parser.add_argument(
        "--test-control-sample",
        type=str,
        required=True,
        help="Untreated control sample_id for test query condition (e.g. PC9_ctrl_d0).",
    )
    parser.add_argument(
        "--test-treated-sample",
        type=str,
        required=True,
        help="Ground-truth treated sample_id for test query condition (e.g. PC9_osi_d7).",
    )
    parser.add_argument(
        "--pred-npy",
        action="append",
        default=[],
        metavar="MODEL=PATH",
        help="External runner prediction artifact mapping MODEL=PATH (.npy or .h5ad). Repeatable.",
    )
    parser.add_argument(
        "--out-parquet",
        type=Path,
        required=True,
        help="Destination path for standardized .parquet leaderboard output.",
    )
    parser.add_argument(
        "--n-bootstraps",
        type=int,
        default=100,
        help="Number of bootstrap resamples for 95%% confidence intervals (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute CLI benchmark run and print wide summary leaderboard."""
    args = build_arg_parser().parse_args(argv)
    train_lines = _parse_train_lines(args.train_lines)
    external_preds = _parse_pred_mappings(args.pred_npy)

    train_adata, test_ctrl_adata, test_trt_adata = _load_backed_split_slices(
        args.h5ad,
        train_lines=train_lines,
        test_control_sample=args.test_control_sample,
        test_treated_sample=args.test_treated_sample,
    )

    leaderboard_df = run_condition_benchmark(
        train_adata,
        test_ctrl_adata,
        test_trt_adata,
        external_predictions=external_preds,
        n_bootstraps=args.n_bootstraps,
        seed=args.seed,
    )

    out_path: Path = args.out_parquet
    out_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard_df.write_parquet(out_path)

    reloaded = pl.read_parquet(out_path)
    validate_leaderboard_parquet(reloaded)

    wide_df = summarize_leaderboard_wide(reloaded)
    top_three = tuple(wide_df["model_name"].to_list()[:3])
    if top_three != MANDATORY_BASELINE_NAMES:
        raise AssertionError(
            f"Mandatory baseline ordering violated: expected {MANDATORY_BASELINE_NAMES}, "
            f"got {top_three}."
        )

    with pl.Config(
        tbl_cols=16,
        tbl_rows=100,
        tbl_width_chars=240,
        fmt_str_lengths=64,
    ):
        print(wide_df)
    print(f"\nWrote validated leaderboard ({reloaded.height} rows) to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
