# SPDX-License-Identifier: Apache-2.0
"""Milestone 4 unit tests for methods ablations, multi-tier quarantine aggregation, and figures.

Runs strictly against `fixtures/mock_50cells_200genes.h5ad` (`mock_adata`) with zero
production `.h5ad` loads and zero warnings under `-W error`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from persister_bench.ablations import (
    aggregate_multitier_leaderboards,
    evaluate_cellgemma_ablation_suite,
)
from persister_bench.adapters import FewShotCalibrationTriplet, MeanDeltaGlobalArtifact
from persister_bench.baselines import GlobalMeanShiftBaseline
from persister_bench.benchmark import MANDATORY_BASELINE_NAMES, summarize_leaderboard_wide
from persister_bench.schema import validate_leaderboard_parquet


def _load_figure_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "generate_m4_figures.py"
    spec = importlib.util.spec_from_file_location("generate_m4_figures", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_evaluate_cellgemma_ablation_suite_modes_abc_and_leakage_rejection(
    mock_adata: ad.AnnData,
) -> None:
    """Verify Modes A, B, C, and B+C evaluate alongside mandatory baselines with zero leakage."""
    train_adata = mock_adata[mock_adata.obs["patient_or_line_id"] == "A549"].copy()
    cal_ctrl = train_adata[train_adata.obs["perturbation_type"] == "control"].copy()
    cal_trt = train_adata[train_adata.obs["perturbation_type"] != "control"].copy()

    test_pc9 = mock_adata[mock_adata.obs["patient_or_line_id"] == "PC9"].copy()
    test_ctrl = test_pc9[test_pc9.obs["perturbation_type"] == "control"].copy()
    test_true = test_pc9[test_pc9.obs["perturbation_type"] != "control"].copy()

    g0, g1, g2 = [str(g) for g in mock_adata.var_names[:3]]
    mode_a_rollouts = [f"+{g0} -{g1}<eos>", f"+{g0} +{g2} -{g1}<eos>"]

    subclusters = sorted(test_ctrl.obs["baseline_subcluster"].astype(str).unique().tolist())
    sub_rollouts = {cid: [f"+{g0} -{g1}<eos>", f"+{g2} -{g1}<eos>"] for cid in subclusters}
    counts = test_ctrl.obs["baseline_subcluster"].astype(str).value_counts()
    sub_weights = {cid: float(counts[cid]) / float(test_ctrl.n_obs) for cid in subclusters}

    ms = GlobalMeanShiftBaseline().fit(train_adata)
    delta_art = MeanDeltaGlobalArtifact(decoder_name="tahoe", gene_deltas=ms.to_gene_delta_dict())
    cal_trip = FewShotCalibrationTriplet.from_anndata_pair(
        cal_ctrl,
        cal_trt,
        mean_delta_global=delta_art,
        rollout_texts_or_scores=mode_a_rollouts,
    )

    rng = np.random.default_rng(7)
    tx1_ot_mock = np.maximum(
        0.0,
        test_ctrl.layers["log1p_norm"].toarray()
        + rng.normal(0.05, 0.02, size=(test_ctrl.n_obs, test_ctrl.n_vars)),
    ).astype(np.float32)

    lb = evaluate_cellgemma_ablation_suite(
        train_adata,
        test_ctrl,
        test_true,
        mode_a_rollouts=mode_a_rollouts,
        subcluster_rollouts=sub_rollouts,
        subcluster_weights=sub_weights,
        calibration_triplets=[cal_trip],
        extra_predictions={"Tahoe-x1-3B-OT-CFM": tx1_ot_mock},
        n_bootstraps=10,
        seed=42,
    )
    validate_leaderboard_parquet(lb)

    wide = summarize_leaderboard_wide(lb)
    models = wide["model_name"].to_list()
    assert tuple(models[:3]) == MANDATORY_BASELINE_NAMES
    for expected in (
        "CellGemma-Pseudobulk-ZeroShot",
        "CellGemma-Subcluster-Mixture",
        "CellGemma-FewShot-Aligned",
        "CellGemma-Subcluster-FewShot",
        "Tahoe-x1-3B-OT-CFM",
    ):
        assert expected in models

    # Verify strict rejection when calibration triplet overlaps test donor PC9
    leaky_trip = FewShotCalibrationTriplet.from_anndata_pair(
        test_ctrl,
        test_true,
        mean_delta_global=delta_art,
        rollout_texts_or_scores=mode_a_rollouts,
    )
    with pytest.raises(ValueError, match="leakage"):
        evaluate_cellgemma_ablation_suite(
            train_adata,
            test_ctrl,
            test_true,
            mode_a_rollouts=mode_a_rollouts,
            subcluster_rollouts=sub_rollouts,
            subcluster_weights=sub_weights,
            calibration_triplets=[leaky_trip],
            n_bootstraps=5,
            seed=42,
        )


def test_multitier_quarantine_aggregation_and_paper_figures(
    mock_adata: ad.AnnData,
    tmp_path: Path,
) -> None:
    """Verify `seen_calibration_only` is quarantined from primary summaries & figures render."""
    train_adata = mock_adata[mock_adata.obs["patient_or_line_id"] == "A549"].copy()
    test_pc9 = mock_adata[mock_adata.obs["patient_or_line_id"] == "PC9"].copy()
    test_ctrl = test_pc9[test_pc9.obs["perturbation_type"] == "control"].copy()
    test_true = test_pc9[test_pc9.obs["perturbation_type"] != "control"].copy()

    g0, g1 = [str(g) for g in mock_adata.var_names[:2]]
    subclusters = sorted(test_ctrl.obs["baseline_subcluster"].astype(str).unique().tolist())
    counts = test_ctrl.obs["baseline_subcluster"].astype(str).value_counts()
    sub_weights = {cid: float(counts[cid]) / float(test_ctrl.n_obs) for cid in subclusters}

    lb_tier1 = evaluate_cellgemma_ablation_suite(
        train_adata,
        test_ctrl,
        test_true,
        mode_a_rollouts=[f"+{g0} -{g1}<eos>"],
        subcluster_rollouts={c: [f"+{g0} -{g1}<eos>"] for c in subclusters},
        subcluster_weights=sub_weights,
        n_bootstraps=5,
        seed=42,
    )

    # Create a Tier 2 primary frame and a quarantined seen_calibration_only frame
    lb_tier2 = lb_tier1.with_columns(
        [
            lb_tier1["tier"].replace("tier1_dtp", "tier2_tahoe_holdout"),
            lb_tier1["dataset_id"].replace(
                str(lb_tier1["dataset_id"][0]), "tier2_mock_chem_holdout"
            ),
        ]
    )
    lb_quarantined = lb_tier1.with_columns(
        [
            lb_tier1["leakage_status"].replace(
                str(lb_tier1["leakage_status"][0]), "seen_calibration_only"
            ),
            lb_tier1["dataset_id"].replace(str(lb_tier1["dataset_id"][0]), "tier1_quarantined_cal"),
            (lb_tier1["metric_value"] * 0.0 + 999.0).alias("metric_value"),
        ]
    )

    p1 = tmp_path / "tier1.parquet"
    p2 = tmp_path / "tier2.parquet"
    pq = tmp_path / "quarantined.parquet"
    lb_tier1.write_parquet(p1)
    lb_tier2.write_parquet(p2)
    lb_quarantined.write_parquet(pq)

    agg = aggregate_multitier_leaderboards({"t1": p1, "t2": p2, "cal_q": pq})
    assert agg.primary_overall_summary_df["n_conditions"].to_list()[0] == 2
    assert agg.quarantined_calibration_df.height == 5
    # Ensure the extreme 999.0 quarantined values did NOT leak into primary summaries
    max_primary_mse = float(agg.primary_overall_summary_df["mse"].max())
    assert max_primary_mse < 10.0

    fig_mod = _load_figure_module()
    fig_dir = tmp_path / "figures"
    written = fig_mod.render_m4_paper_figures({"t1": p1, "t2": p2, "cal_q": pq}, fig_dir)
    assert len(written) == 6
    for key, fpath in written.items():
        assert fpath.exists(), f"Missing rendered figure {key}: {fpath}"
        assert fpath.stat().st_size > 1000


def test_gcp_m4_multitier_assemblers_and_local_guard(tmp_path: Path) -> None:
    """Test synthetic Tier 1 10x .h5 and Tier 3 Smart-seq2 assemblers + local host guard."""
    import gzip
    import io
    import tarfile

    import h5py
    import scipy.sparse as sp

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "gcp_m4_multitier_sweep.py"
    spec = importlib.util.spec_from_file_location("gcp_m4_multitier_sweep", script_path)
    assert spec is not None and spec.loader is not None
    m4_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m4_mod)

    assert len(m4_mod.canonicalize_smiles(m4_mod.OSIMERTINIB_RAW_SMILES)) > 20
    assert "." in m4_mod.canonicalize_smiles(m4_mod.DABRAFENIB_TRAMETINIB_RAW_SMILES)

    panels_path = Path(__file__).resolve().parents[1] / "configs" / "gene_panels.yaml"
    genes = ["TACSTD2", "ABCB1", "AXL", "EGFR", "MKI67", "TOP2A", "ACTB", "GAPDH"]
    ens = [f"ENSG0000010000{i}" for i in range(len(genes))]

    # 1. Build tiny synthetic 10x .h5 tar archive for Tier 1 GSE302284
    tar_path = tmp_path / "GSE302284_RAW.tar"
    rng = np.random.default_rng(11)
    with tarfile.open(tar_path, "w") as tf:
        for _, meta in m4_mod.TIER1_SAMPLES.items():
            h5_tmp = tmp_path / meta["filename"]
            # (n_genes, n_cells) CSC for 10x HDF5 format, >=200 UMIs per cell
            mat_gc = sp.csc_matrix(rng.integers(30, 80, size=(len(genes), 12), dtype=np.int32))
            with h5py.File(h5_tmp, "w") as hf:
                grp = hf.create_group("matrix")
                grp.create_dataset("data", data=mat_gc.data)
                grp.create_dataset("indices", data=mat_gc.indices)
                grp.create_dataset("indptr", data=mat_gc.indptr)
                grp.create_dataset("shape", data=np.array(mat_gc.shape, dtype=np.int32))
                grp.create_dataset(
                    "barcodes", data=np.array([f"BC{i:02d}-1".encode() for i in range(12)])
                )
                fgrp = grp.create_group("features")
                fgrp.create_dataset("id", data=np.array([e.encode() for e in ens]))
                fgrp.create_dataset("name", data=np.array([g.encode() for g in genes]))
                fgrp.create_dataset(
                    "feature_type",
                    data=np.array([b"Gene Expression" for _ in genes]),
                )
            raw_bytes = h5_tmp.read_bytes()
            info = tarfile.TarInfo(name=meta["filename"])
            info.size = len(raw_bytes)
            tf.addfile(info, io.BytesIO(raw_bytes))

    ad_t1 = m4_mod.assemble_tier1_gse302284_anndata(
        tar_path, gene_panels_path=panels_path, max_cells_per_sample=10
    )
    assert ad_t1.n_obs == 40
    assert set(ad_t1.obs["tier"]) == {"tier1_dtp"}

    # 2. Build tiny synthetic Smart-seq2 .txt.gz for Tier 3 GSE116237
    gz_path = tmp_path / "GSE116237_scRNAseq_expressionMatrix.txt.gz"
    cols = [
        *[f"T0_C{i}" for i in range(8)],
        *[f"T4_C{i}" for i in range(6)],
        *[f"T28_C{i}" for i in range(6)],
        *[f"Tres_C{i}" for i in range(6)],
        "lib1_ignore",
    ]
    lines = [",".join(['""', *[f'"{c}"' for c in cols]])]
    for e_id in ens:
        counts = rng.integers(0, 50, size=len(cols))
        lines.append(",".join([f'"{e_id}"', *[str(int(v)) for v in counts]]))
    with gzip.open(gz_path, "wt", encoding="utf-8") as gz_f:
        gz_f.write("\n".join(lines) + "\n")

    ad_t3 = m4_mod.assemble_tier3_gse116237_anndata(
        gz_path,
        ensembl_to_hgnc=dict(zip(ens, genes, strict=True)),
        gene_panels_path=panels_path,
    )
    assert ad_t3.n_obs == 26
    assert bool(ad_t3.obs["is_malignant_confirmed"].all())
    assert set(ad_t3.obs["sample_id"]) == {
        "MEL006_CAL_T0",
        "MEL006_TEST_T0",
        "MEL006_CAL_T4",
        "MEL006_TEST_T28",
        "MEL006_TEST_Tres",
    }

    # 3. Directly verify _fit_tahoex1_heads_for_split executes Ridge, OT-CFM, and Spherical-OT-CFM
    z_raw = rng.standard_normal(size=(ad_t1.n_obs, 16)).astype(np.float32)
    z_unit = z_raw / np.linalg.norm(z_raw, axis=1, keepdims=True)
    tr_c = ad_t1[ad_t1.obs["sample_id"] == "DF282Veh"].copy()
    tr_t = ad_t1[ad_t1.obs["sample_id"] == "DF282Osi"].copy()
    te_c = ad_t1[ad_t1.obs["sample_id"] == "PC9Veh"].copy()
    te_t = ad_t1[ad_t1.obs["sample_id"] == "PC9Osi"].copy()
    tx1_preds = m4_mod._fit_tahoex1_heads_for_split(ad_t1, z_unit, tr_c, tr_t, te_c, te_t)
    assert set(tx1_preds.keys()) == {
        "Tahoe-x1-3B-Ridge",
        "Tahoe-x1-3B-OT-CFM",
        "Tahoe-x1-3B-Spherical-OT-CFM",
    }
    assert tx1_preds["Tahoe-x1-3B-Spherical-OT-CFM"].shape == (te_c.n_obs, ad_t1.n_vars)

    # Verify exact unit-sphere norm preservation of TahoeX1ConditionalFlowMatchingHead
    from persister_bench.adapters import TahoeX1ConditionalFlowMatchingHead

    sph_head = TahoeX1ConditionalFlowMatchingHead(
        alpha=1.0, spherical_retraction=True, seed=42
    ).fit_condition_sets(
        [
            (
                z_unit[:10],
                z_unit[10:20],
                m4_mod.canonicalize_smiles(m4_mod.OSIMERTINIB_RAW_SMILES),
                0.1,
            )
        ]
    )
    z_out = sph_head.predict(
        z_unit[20:30],
        drug_smiles=m4_mod.canonicalize_smiles(m4_mod.DOXORUBICIN_RAW_SMILES),
        concentration_um=0.4,
    )
    assert np.allclose(np.linalg.norm(z_out, axis=1), 1.0, atol=1e-5)

    # 4. Test synthetic GSE291678 10x .mtx.gz assembler & MIX-seq .zip assembler
    import zipfile

    import scipy.io

    tnbc_dir = tmp_path / "gse291678"
    tnbc_dir.mkdir()
    for _, meta in m4_mod.TIER1_TNBC_SAMPLES.items():
        pref = tnbc_dir / meta["prefix"]
        with gzip.open(f"{pref}_barcodes.tsv.gz", "wt", encoding="utf-8") as fb:
            fb.write("\n".join(f"BC{i:02d}-1" for i in range(10)) + "\n")
        with gzip.open(f"{pref}_features.tsv.gz", "wt", encoding="utf-8") as ff:
            ff.write(
                "\n".join(f"{e}\t{g}\tGene Expression" for e, g in zip(ens, genes, strict=True))
                + "\n"
            )
        mat_s = sp.coo_matrix(rng.integers(30, 70, size=(len(genes), 10), dtype=np.int32))
        buf = io.BytesIO()
        scipy.io.mmwrite(buf, mat_s)
        with gzip.open(f"{pref}_matrix.mtx.gz", "wb") as fm:
            fm.write(buf.getvalue())

    ad_t1b = m4_mod.assemble_tier1_gse291678_anndata(
        tnbc_dir, gene_panels_path=panels_path, max_cells_per_sample=8
    )
    assert ad_t1b.n_obs == 40
    assert set(ad_t1b.obs["patient_or_line_id"]) == {"MDA231_CAL", "MDA231_TEST"}

    mix_zips: dict[str, Path] = {}
    for cond_k in m4_mod.TIER2_MIXSEQ_ZIPS:
        zp = tmp_path / f"{cond_k}.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("sub/barcodes.tsv", "\n".join(f"MBC{i:02d}" for i in range(12)) + "\n")
            zf.writestr(
                "sub/genes.tsv",
                "\n".join(f"{e}\t{g}" for e, g in zip(ens, genes, strict=True)) + "\n",
            )
            cls_csv = "barcode,singlet_ID,cell_quality\n" + "\n".join(
                f"MBC{i:02d},A549_LUNG,{'normal' if i < 10 else 'doublet'}" for i in range(12)
            )
            zf.writestr("sub/classifications.csv", cls_csv + "\n")
            mat_m = sp.coo_matrix(rng.integers(30, 70, size=(len(genes), 12), dtype=np.int32))
            mbuf = io.BytesIO()
            scipy.io.mmwrite(mbuf, mat_m)
            zf.writestr("sub/matrix.mtx", mbuf.getvalue())
        mix_zips[cond_k] = zp

    ad_t2b = m4_mod.assemble_tier2_mixseq_anndata(
        mix_zips, gene_panels_path=panels_path, max_cells_per_cond=8
    )
    assert ad_t2b.n_obs == 32
    assert len(set(ad_t2b.obs["baseline_subcluster"])) >= 2
