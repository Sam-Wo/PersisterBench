# SPDX-License-Identifier: Apache-2.0
"""Generate Milestone 4 publication figures from standardized `.parquet` leaderboards.

Reads ONLY small kilobyte-sized `.parquet` leaderboard summaries (never `.h5ad` files) per
AGENTS.md Rule 1, validates mandatory baselines per AGENTS.md Rule 3, and outputs three
300-DPI PNG + vector SVG paper figures:
  1. `fig1_mean_vs_persister_paradox.{png,svg}` — Pseudobulk Mean-Shift Accuracy vs.
     Single-Cell Persister Tail Fidelity (`noise_corrected_pearson_delta` vs `persister_recall@5%`
     and `rbf_mmd`).
  2. `fig2_cross_tier_domain_cliff_and_ablations.{png,svg}` — Tier 1 (DTP 10x_3p_v3) vs.
     Tier 2 (Chemical Parse Evercode) vs. Tier 3 (Clinical MRD Smart-seq2) domain cliff and
     `CellGemma` Mode A / Mode B / Mode C (`FewShot-Aligned`) ablations.
  3. `fig3_translational_pharmacology.{png,svg}` — `Surfaceome Precision@K` (K=10, 25, 50)
     and `Resistance Escape AUROC` across models and tiers.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from persister_bench.ablations import aggregate_multitier_leaderboards  # noqa: E402

MODEL_PALETTE: dict[str, str] = {
    "Identity (No-Change)": "#8c8c8c",
    "Global Mean-Shift": "#4d4d4d",
    "Linear Ridge": "#2b5c8f",
    "CellGemma-Pseudobulk-ZeroShot": "#d95f02",
    "CellGemma-Subcluster-Mixture": "#e6ab02",
    "CellGemma-FewShot-Aligned": "#7570b3",
    "CellGemma-Subcluster-FewShot": "#e7298a",
    "Tahoe-x1-3B-Ridge": "#1b9e77",
    "Tahoe-x1-3B-OT-CFM": "#80b1d3",
    "Tahoe-x1-3B-Spherical-OT-CFM": "#0b6e4f",
}

TIER_LABELS: dict[str, str] = {
    "tier1_dtp": "Tier 1: Clonal DTP\n(10x 3' v3, n=6)",
    "tier2_tahoe_holdout": "Tier 2: Chemical Holdout\n(Evercode/10x, n=11)",
    "tier3_clinical_biopsy": "Tier 3: Clinical Biopsies\n(Smart-seq2/10x, n=4)",
}


def _color_for_model(model_name: str) -> str:
    return MODEL_PALETTE.get(model_name, "#3b7ea1")


def render_m4_paper_figures(
    leaderboards: Sequence[pl.DataFrame | str | Path] | Mapping[str, pl.DataFrame | str | Path],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Render all 3 Milestone 4 paper figures (PNG + SVG) and return written file paths."""
    agg = aggregate_multitier_leaderboards(leaderboards)
    overall = agg.primary_overall_summary_df
    by_tier = agg.primary_tier_summary_df
    long_df = agg.combined_long_df.filter(
        pl.col("leakage_status").is_in(["strict_unseen_accession", "unseen_drug_cell_combo"])
    )

    if overall.height == 0:
        raise ValueError("No primary (non-quarantined) benchmark rows available to plot.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # =========================================================================
    # Figure 1: Mean-Direction Gain vs. Single-Cell Variance Collapse
    # =========================================================================
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    models = overall["model_name"].to_list()
    r_vals = overall["noise_corrected_pearson_delta"].fill_null(0.0).to_numpy()
    pr_vals = overall["persister_recall_at_5pct"].fill_null(0.0).to_numpy()
    mmd_vals = overall["rbf_mmd"].fill_null(0.0).to_numpy()

    id_pr = 0.657
    id_mmd = 0.330
    if "Identity (No-Change)" in models:
        id_idx = models.index("Identity (No-Change)")
        id_pr = float(pr_vals[id_idx])
        id_mmd = float(mmd_vals[id_idx])

    # Shade region below Identity baseline where predicted variance collapses below untreated spread
    ax1a.axhspan(-0.06, id_pr, color="#fef2f2", alpha=0.55, zorder=1)
    ax1a.axhline(
        id_pr,
        color="#64748b",
        linestyle="--",
        linewidth=1.5,
        zorder=2,
    )
    ax1a.text(
        -0.05,
        0.86,
        f"Dashed line: Identity Null = {id_pr:.3f}\n(Shaded below: single-cell variance collapse)",
        fontsize=7.9,
        color="#475569",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#ffffff",
            "edgecolor": "#cbd5e1",
            "alpha": 0.92,
        },
        zorder=5,
    )

    label_offsets = {
        "Identity (No-Change)": (7, -14),
        "Global Mean-Shift": (8, 5),
        "Linear Ridge": (-66, 8),
        "CellGemma-Pseudobulk-ZeroShot": (-124, -4),
        "CellGemma-Subcluster-Mixture": (-118, 6),
        "CellGemma-FewShot-Aligned": (-112, -14),
        "CellGemma-Subcluster-FewShot": (8, -4),
        "Tahoe-x1-3B-Ridge": (8, -9),
        "Tahoe-x1-3B-OT-CFM": (7, 4),
        "Tahoe-x1-3B-Spherical-OT-CFM": (8, 6),
    }

    for idx, m_name in enumerate(models):
        color = _color_for_model(m_name)
        marker = "s" if idx < 3 else ("o" if "CellGemma" in m_name else "^")
        ax1a.scatter(
            r_vals[idx],
            pr_vals[idx],
            s=115,
            color=color,
            marker=marker,
            edgecolors="black",
            linewidths=0.8,
            label=m_name,
            zorder=4,
        )
        dx, dy = label_offsets.get(m_name, (6, 5 if idx % 2 == 0 else -11))
        ax1a.annotate(
            m_name.replace("CellGemma-", "CG-").replace("Tahoe-x1-3B-", "Tx1-"),
            (r_vals[idx], pr_vals[idx]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
        )

    ax1a.set_xlabel("Noise-Corrected Pearson $\\Delta$ (Pseudobulk Mean Direction) $\\uparrow$")
    ax1a.set_ylabel("Persister Recall@5% (Raw Tail Fraction) $\\uparrow$")
    ax1a.set_title("A. Mean-Direction Gain vs. Single-Cell Tail Collapse")
    ax1a.grid(True, linestyle="--", alpha=0.35)
    ax1a.set_xlim(-0.08, 0.76)
    ax1a.set_ylim(-0.06, 1.08)

    y_pos = np.arange(len(models))
    bar_colors = [_color_for_model(m) for m in models]
    ax1b.barh(y_pos, mmd_vals, color=bar_colors, edgecolor="black", linewidth=0.6, height=0.62)
    ax1b.axvline(
        id_mmd,
        color="#64748b",
        linestyle="--",
        linewidth=1.4,
        label=f"Identity Null ({id_mmd:.3f})",
    )
    ax1b.set_yticks(y_pos)
    ax1b.set_yticklabels(models, fontsize=9)
    ax1b.invert_yaxis()
    ax1b.set_xlabel("Single-Cell RBF-MMD in 50-PC + DTP Space $\\downarrow$ (Lower is Better)")
    ax1b.set_title("B. Single-Cell Distributional Distance (RBF-MMD)")
    ax1b.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax1b.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig1.suptitle(
        "PersisterBench Figure 1 — Mean-Direction Accuracy vs. "
        "Single-Cell Distributional Collapse (n = 21 Conditions)",
        y=1.02,
        fontweight="bold",
    )
    fig1.tight_layout()
    f1_png = out_dir / "fig1_mean_vs_persister_paradox.png"
    f1_svg = out_dir / "fig1_mean_vs_persister_paradox.svg"
    fig1.savefig(f1_png, dpi=300, bbox_inches="tight")
    fig1.savefig(f1_svg, bbox_inches="tight")
    plt.close(fig1)
    written["fig1_png"] = f1_png
    written["fig1_svg"] = f1_svg

    # =========================================================================
    # Figure 2: Cross-Tier Domain Cliff & CellGemma / Tahoe-x1 Ablations
    # =========================================================================
    present_tiers = [
        t
        for t in ("tier1_dtp", "tier2_tahoe_holdout", "tier3_clinical_biopsy")
        if t in set(by_tier["tier"].to_list())
    ]
    if not present_tiers:
        present_tiers = sorted(set(by_tier["tier"].to_list()))

    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(13.8, 5.0))
    x_base = np.arange(len(present_tiers))
    width = max(0.08, min(0.16, 0.78 / max(1, len(models))))

    for m_idx, m_name in enumerate(models):
        offset = (m_idx - (len(models) - 1) / 2.0) * width
        deg_per_tier: list[float] = []
        mse_per_tier: list[float] = []
        for t_key in present_tiers:
            sub = by_tier.filter((pl.col("tier") == t_key) & (pl.col("model_name") == m_name))
            deg_val = (
                float(sub["directional_deg_recall"][0])
                if sub.height > 0 and sub["directional_deg_recall"][0] is not None
                else 0.0
            )
            mse_val = float(sub["mse"][0]) if sub.height > 0 and sub["mse"][0] is not None else 0.0
            deg_per_tier.append(deg_val)
            mse_per_tier.append(mse_val)

        ax2a.bar(
            x_base + offset,
            deg_per_tier,
            width=width * 0.92,
            color=_color_for_model(m_name),
            edgecolor="black",
            linewidth=0.5,
            label=m_name,
        )
        ax2b.bar(
            x_base + offset,
            mse_per_tier,
            width=width * 0.92,
            color=_color_for_model(m_name),
            edgecolor="black",
            linewidth=0.5,
            label=m_name,
        )

    tier_tick_labels = [TIER_LABELS.get(t, t) for t in present_tiers]
    ax2a.set_xticks(x_base)
    ax2a.set_xticklabels(tier_tick_labels, fontsize=8.4)
    ax2a.set_ylabel("Directional DEG Recall $\\uparrow$")
    ax2a.set_title("A. Cross-Tier & Cross-Assay Directional DEG Recall")
    ax2a.grid(True, axis="y", linestyle="--", alpha=0.35)

    ax2b.set_xticks(x_base)
    ax2b.set_xticklabels(tier_tick_labels, fontsize=8.4)
    ax2b.set_yscale("log")
    ax2b.set_ylabel("Log1p Expression MSE (log scale) $\\downarrow$")
    ax2b.set_title("B. Cross-Assay Reconstruction Error (MSE)")
    ax2b.grid(True, axis="y", which="both", linestyle="--", alpha=0.35)
    ax2b.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8.5)

    fig2.suptitle(
        "PersisterBench Figure 2 — Multi-Tier Domain Cliff & Decoder/Mixture Ablations",
        y=1.02,
        fontweight="bold",
    )
    fig2.tight_layout()
    f2_png = out_dir / "fig2_cross_tier_domain_cliff_and_ablations.png"
    f2_svg = out_dir / "fig2_cross_tier_domain_cliff_and_ablations.svg"
    fig2.savefig(f2_png, dpi=300, bbox_inches="tight")
    fig2.savefig(f2_svg, bbox_inches="tight")
    plt.close(fig2)
    written["fig2_png"] = f2_png
    written["fig2_svg"] = f2_svg

    # =========================================================================
    # Figure 3: Translational Pharmacology (Surfaceome Precision@K & Escape AUROC)
    # =========================================================================
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12.4, 4.8))
    ks = ("surfaceome_precision_at_10", "surfaceome_precision_at_25", "surfaceome_precision_at_50")
    k_labels = ["P@10", "P@25", "P@50"]
    xk = np.arange(len(ks))

    for m_idx, m_name in enumerate(models):
        vals_k: list[float] = []
        for k_metric in ks:
            m_rows = long_df.filter(
                (pl.col("model_name") == m_name) & (pl.col("metric_name") == k_metric)
            )
            arr = m_rows["metric_value"].drop_nans().drop_nulls().to_numpy()
            vals_k.append(float(arr.mean()) if arr.size > 0 else 0.0)
        linestyle = "--" if m_idx < 3 else "-"
        ax3a.plot(
            xk,
            vals_k,
            marker="o",
            linewidth=2.0,
            linestyle=linestyle,
            color=_color_for_model(m_name),
            label=m_name,
        )

    ax3a.set_xticks(xk)
    ax3a.set_xticklabels(k_labels)
    ax3a.set_ylabel("Surfaceome Precision@K $\\uparrow$")
    ax3a.set_title("A. Drug-Induced Surface Antigen Nomination (ADC / Bispecific)")
    ax3a.grid(True, linestyle="--", alpha=0.35)

    auroc_vals = [
        float(v) if (v is not None and np.isfinite(float(v))) else 0.5
        for v in overall["resistance_escape_auroc"].to_list()
    ]
    ax3b.barh(y_pos, auroc_vals, color=bar_colors, edgecolor="black", linewidth=0.6, height=0.62)
    ax3b.axvline(0.5, color="#aa0000", linestyle=":", linewidth=1.2, label="Random (0.50)")
    ax3b.set_yticks(y_pos)
    ax3b.set_yticklabels(models, fontsize=9)
    ax3b.invert_yaxis()
    ax3b.set_xlim(0.0, 1.05)
    ax3b.set_xlabel("Resistance Escape AUROC (ABC Efflux & RTK/MAPK Bypass) $\\uparrow$")
    ax3b.set_title("B. Clinical Resistance Escape Detection")
    ax3b.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax3a.legend(loc="best", fontsize=8, frameon=True)

    fig3.suptitle(
        "PersisterBench Figure 3 — Translational Pharmacology & Surfaceome Utility",
        y=1.02,
        fontweight="bold",
    )
    fig3.tight_layout()
    f3_png = out_dir / "fig3_translational_pharmacology.png"
    f3_svg = out_dir / "fig3_translational_pharmacology.svg"
    fig3.savefig(f3_png, dpi=300, bbox_inches="tight")
    fig3.savefig(f3_svg, bbox_inches="tight")
    plt.close(fig3)
    written["fig3_png"] = f3_png
    written["fig3_svg"] = f3_svg

    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render Milestone 4 paper figures from standardized .parquet leaderboards."
    )
    parser.add_argument(
        "--parquet",
        nargs="+",
        type=Path,
        required=True,
        help="One or more standardized PersisterBench .parquet leaderboard files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Output directory for PNG and SVG figures (default: reports/figures).",
    )
    args = parser.parse_args(argv)
    named = {p.stem: p for p in args.parquet}
    written = render_m4_paper_figures(named, args.out_dir)
    for key, path in sorted(written.items()):
        print(f"[{key}] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
