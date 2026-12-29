"""Unit tests for mandatory null and linear baselines (SPEC.md Section 5.1 & AGENTS.md)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from persister_bench.baselines import (
    GlobalMeanShiftBaseline,
    IdentityBaseline,
    RidgeContextProbe,
    morgan_fingerprint_2048,
)
from persister_bench.schema import SchemaValidationError


def _split_train_test_mcf7(adata: ad.AnnData) -> tuple[ad.AnnData, ad.AnnData, str, float]:
    """Split mock_adata into disjoint train (PC9, A549) and test control (MCF7) splits."""
    pids = adata.obs["patient_or_line_id"].astype(str)
    pert = adata.obs["perturbation_type"].astype(str)

    train_adata = adata[pids.isin(["PC9", "A549"])].copy()
    test_ctrl_adata = adata[(pids == "MCF7") & (pert == "control")].copy()
    mcf7_treated = adata[(pids == "MCF7") & (pert != "control")]

    lapatinib_smiles = str(mcf7_treated.obs["drug_smiles"].iloc[0])
    lapatinib_conc = float(mcf7_treated.obs["concentration_um"].iloc[0])
    return train_adata, test_ctrl_adata, lapatinib_smiles, lapatinib_conc


def test_all_baselines_shape_dtype_non_negativity_and_sparse_dense(
    mock_adata: ad.AnnData,
) -> None:
    """All 3 baselines return float32, non-negative (N, G) arrays on sparse and dense layers."""
    train_adata, test_ctrl, lap_smiles, lap_conc = _split_train_test_mcf7(mock_adata)
    expected_shape = (test_ctrl.n_obs, test_ctrl.n_vars)
    assert expected_shape == (3, 200)

    id_model = IdentityBaseline().fit(train_adata)
    ms_model = GlobalMeanShiftBaseline().fit(train_adata)
    ridge_model = RidgeContextProbe(seed=42).fit(train_adata)

    preds = {
        "identity": id_model.predict(test_ctrl),
        "mean_shift": ms_model.predict(test_ctrl),
        "ridge": ridge_model.predict(test_ctrl, drug_smiles=lap_smiles, concentration_um=lap_conc),
    }

    for name, pred in preds.items():
        assert isinstance(pred, np.ndarray), f"{name} must return np.ndarray"
        assert pred.shape == expected_shape, f"{name} wrong shape {pred.shape}"
        assert pred.dtype == np.float32, f"{name} wrong dtype {pred.dtype}"
        assert np.isfinite(pred).all(), f"{name} produced non-finite values"
        assert bool((pred >= 0.0).all()), f"{name} produced negative log1p expression"

    # Identity must equal X_control exactly and remain unaliased even when input layer is dense
    x_ctrl_expected = test_ctrl.layers["log1p_norm"].toarray()
    assert np.array_equal(preds["identity"], x_ctrl_expected)

    test_ctrl_dense = test_ctrl.copy()
    test_ctrl_dense.layers["log1p_norm"] = x_ctrl_expected.copy()
    pred_id_dense = id_model.predict(test_ctrl_dense)
    assert np.array_equal(pred_id_dense, preds["identity"])
    pred_id_dense[0, 0] = 999.0
    assert float(test_ctrl_dense.layers["log1p_norm"][0, 0]) != 999.0

    # Dense layers produce identical predictions for Mean-Shift and Ridge
    assert np.array_equal(ms_model.predict(test_ctrl_dense), preds["mean_shift"])
    assert np.array_equal(
        ridge_model.predict(test_ctrl_dense, drug_smiles=lap_smiles, concentration_um=lap_conc),
        preds["ridge"],
    )

    # Stateless IdentityBaseline also supports predict() without prior fit()
    stateless_pred = IdentityBaseline().predict(test_ctrl)
    assert np.array_equal(stateless_pred, x_ctrl_expected)


def test_stateful_baselines_require_fit_and_valid_splits(mock_adata: ad.AnnData) -> None:
    """Stateful models raise ValueError before fit() or when train lacks control/treated cells."""
    _, test_ctrl, lap_smiles, lap_conc = _split_train_test_mcf7(mock_adata)

    unfitted_ms = GlobalMeanShiftBaseline()
    with pytest.raises(ValueError, match="fitted"):
        unfitted_ms.predict(test_ctrl)
    with pytest.raises(ValueError, match="fitted"):
        unfitted_ms.to_gene_delta_dict()

    unfitted_ridge = RidgeContextProbe()
    with pytest.raises(ValueError, match="fitted"):
        unfitted_ridge.predict(test_ctrl, drug_smiles=lap_smiles, concentration_um=lap_conc)
    with pytest.raises(ValueError, match="fitted"):
        unfitted_ridge.build_features(test_ctrl, drug_smiles=lap_smiles, concentration_um=lap_conc)

    only_ctrl = mock_adata[mock_adata.obs["perturbation_type"] == "control"].copy()
    only_treated = mock_adata[mock_adata.obs["perturbation_type"] != "control"].copy()

    for cls in (GlobalMeanShiftBaseline, RidgeContextProbe):
        with pytest.raises(ValueError, match="non-control"):
            cls().fit(only_ctrl)
        with pytest.raises(ValueError, match="control"):
            cls().fit(only_treated)


def test_global_mean_shift_deltas_and_seen_vs_unseen_drug_modes(
    mock_adata: ad.AnnData,
) -> None:
    """Verify GlobalMeanShiftBaseline delta dictionary export and seen/unseen drug handling."""
    train_adata, test_ctrl, _, _ = _split_train_test_mcf7(mock_adata)

    ms_pure = GlobalMeanShiftBaseline(use_drug_specific_if_seen=False).fit(train_adata)
    delta_dict = ms_pure.to_gene_delta_dict()
    assert len(delta_dict) == mock_adata.n_vars == 200
    assert tuple(delta_dict.keys()) == tuple(mock_adata.var_names)
    assert all(isinstance(v, float) for v in delta_dict.values())

    # Upregulated surfaceome/efflux markers in fixture should have positive global mean shift
    assert delta_dict["TACSTD2"] > 0.0
    assert delta_dict["ABCB1"] > 0.0

    # Drug-specific export works for seen training drugs and raises KeyError for unseen test drugs
    osi_dict = ms_pure.to_gene_delta_dict(drug_name="osimertinib")
    assert len(osi_dict) == 200
    with pytest.raises(KeyError, match="lapatinib"):
        ms_pure.to_gene_delta_dict(drug_name="lapatinib")

    # Pure Global Mean-Shift ignores drug_name even for seen compounds
    pred_default = ms_pure.predict(test_ctrl)
    pred_pure_with_seen_name = ms_pure.predict(test_ctrl, drug_name="osimertinib")
    assert np.array_equal(pred_default, pred_pure_with_seen_name)

    # Drug-specific mode uses per-drug delta when seen and falls back to global delta when unseen
    ms_drug_opt = GlobalMeanShiftBaseline(use_drug_specific_if_seen=True).fit(train_adata)
    pred_unseen_lapatinib = ms_drug_opt.predict(test_ctrl, drug_name="lapatinib")
    assert np.array_equal(pred_unseen_lapatinib, pred_default)

    pred_seen_stat3 = ms_drug_opt.predict(test_ctrl, drug_name="STAT3")
    assert not np.array_equal(pred_seen_stat3, pred_default)


def test_morgan_fingerprint_and_ridge_feature_layout_2177(mock_adata: ad.AnnData) -> None:
    """Verify exact 2177-dim [PCA_128 || MorganFP_2048 || log10_uM] layout and dose sensitivity."""
    train_adata, test_ctrl, lap_smiles, _ = _split_train_test_mcf7(mock_adata)
    osi_smiles = str(
        train_adata.obs.loc[train_adata.obs["drug_name"] == "osimertinib", "drug_smiles"].iloc[0]
    )

    # 1. Morgan fingerprint properties & validation
    fp_empty = morgan_fingerprint_2048("")
    assert fp_empty.shape == (2048,)
    assert fp_empty.dtype == np.float32
    assert float(fp_empty.sum()) == 0.0

    fp_osi = morgan_fingerprint_2048(osi_smiles)
    fp_lap = morgan_fingerprint_2048(lap_smiles)
    for fp in (fp_osi, fp_lap):
        assert fp.shape == (2048,)
        assert fp.dtype == np.float32
        assert set(np.unique(fp).tolist()).issubset({0.0, 1.0})
        assert float(fp.sum()) > 10.0
    assert not np.array_equal(fp_osi, fp_lap)

    with pytest.raises(ValueError, match="Invalid RDKit SMILES"):
        morgan_fingerprint_2048("INVALID_SMILES_%%%")
    with pytest.raises(ValueError, match="whitespace"):
        morgan_fingerprint_2048("   ")

    # 2. Exact (N, 2177) block layout [0:128], [128:2176], [2176:2177]
    probe = RidgeContextProbe(n_pca_components=128, zero_conc_log10=-6.0, seed=42).fit(train_adata)
    assert probe.feature_dim == 2177
    # train_adata (PC9 + A549) has 8 + 4 = 12 control cells < 128 PCA components
    assert probe.effective_pca_components_ == 12

    conc_um = 0.5
    feats_lap = probe.build_features(test_ctrl, drug_smiles=lap_smiles, concentration_um=conc_um)
    feats_osi = probe.build_features(test_ctrl, drug_smiles=osi_smiles, concentration_um=conc_um)

    assert feats_lap.shape == (test_ctrl.n_obs, 2177)
    assert feats_lap.dtype == np.float32

    # PCA block [0:128]: active columns [0:12], right-padded zeros [12:128]
    pca_active = feats_lap[:, :12]
    pca_pad = feats_lap[:, 12:128]
    assert np.any(pca_active != 0.0)
    assert np.all(pca_pad == 0.0)
    assert np.array_equal(feats_lap[:, :128], feats_osi[:, :128])

    # Morgan FP block [128:2176]
    for row_idx in range(test_ctrl.n_obs):
        assert np.array_equal(feats_lap[row_idx, 128:2176], fp_lap)
        assert np.array_equal(feats_osi[row_idx, 128:2176], fp_osi)
    assert not np.array_equal(feats_lap[:, 128:2176], feats_osi[:, 128:2176])

    # Concentration column [2176]
    expected_log10 = np.float32(np.log10(conc_um))
    assert np.all(feats_lap[:, 2176] == expected_log10)

    # Zero concentration sentinel (e.g. non-chemical condition) and negative dose rejection
    feats_zero_conc = probe.build_features(test_ctrl, drug_smiles="", concentration_um=0.0)
    assert np.all(feats_zero_conc[:, 128:2176] == 0.0)
    assert np.all(feats_zero_conc[:, 2176] == np.float32(-6.0))

    with pytest.raises(ValueError, match="non-negative"):
        probe.build_features(test_ctrl, drug_smiles=lap_smiles, concentration_um=-0.1)

    # 3. Dose sensitivity (0.05 uM vs 5.0 uM) and drug structure sensitivity
    pred_low_dose = probe.predict(test_ctrl, drug_smiles=lap_smiles, concentration_um=0.05)
    pred_high_dose = probe.predict(test_ctrl, drug_smiles=lap_smiles, concentration_um=5.0)
    assert not np.allclose(pred_low_dose, pred_high_dose)

    pred_osi_same_dose = probe.predict(test_ctrl, drug_smiles=osi_smiles, concentration_um=0.05)
    assert not np.allclose(pred_low_dose, pred_osi_same_dose)

    # 4. Batch predict_for_conditions matches per-cell predict
    per_cell_smiles = [lap_smiles, osi_smiles, ""]
    per_cell_concs = [0.05, 5.0, 0.0]
    batch_pred = probe.predict_for_conditions(
        test_ctrl,
        drug_smiles=per_cell_smiles,
        concentration_um=per_cell_concs,
    )
    assert batch_pred.shape == (3, 200)
    assert batch_pred.dtype == np.float32
    for i, (smi, c_val) in enumerate(zip(per_cell_smiles, per_cell_concs, strict=True)):
        single_pred = probe.predict(
            test_ctrl[i : i + 1].copy(), drug_smiles=smi, concentration_um=c_val
        )
        assert np.allclose(batch_pred[i : i + 1], single_pred, atol=1e-6)


def test_strict_zero_train_to_test_leakage_invariance_and_disjoint_guardrails(
    mock_adata: ad.AnnData,
) -> None:
    """Prove bit-for-bit zero test leakage for GlobalMeanShiftBaseline and RidgeContextProbe."""
    # 1. Clean split: train on ["PC9", "A549"], evaluate on held-out "MCF7" controls
    train_clean, test_ctrl_clean, lap_smiles, lap_conc = _split_train_test_mcf7(mock_adata)

    ms_clean = GlobalMeanShiftBaseline().fit(train_clean)
    pred_ms_clean = ms_clean.predict(test_ctrl_clean)

    ridge_clean = RidgeContextProbe(seed=42).fit(train_clean)
    pred_ridge_clean = ridge_clean.predict(
        test_ctrl_clean, drug_smiles=lap_smiles, concentration_um=lap_conc
    )

    # 2. Corrupted copy of mock_adata: overwrite ALL test (MCF7) treated cells with +9.0
    corrupted_adata = mock_adata.copy()
    mcf7_treated_mask = (
        (corrupted_adata.obs["patient_or_line_id"].astype(str) == "MCF7")
        & (corrupted_adata.obs["perturbation_type"].astype(str) != "control")
    ).to_numpy()
    assert int(mcf7_treated_mask.sum()) == 3

    corrupted_log1p = corrupted_adata.layers["log1p_norm"].toarray().astype(np.float32)
    corrupted_log1p[mcf7_treated_mask, :] = np.float32(9.0)
    corrupted_adata.layers["log1p_norm"] = sp.csr_matrix(corrupted_log1p, dtype=np.float32)

    corrupted_counts = corrupted_adata.X.toarray().astype(np.int32)
    corrupted_counts[mcf7_treated_mask, :] = np.int32(50000)
    corrupted_adata.X = sp.csr_matrix(corrupted_counts, dtype=np.int32)

    # Re-split using the exact same split logic and re-fit fresh models
    train_corrupted, test_ctrl_from_corrupted, _, _ = _split_train_test_mcf7(corrupted_adata)

    ms_corrupted = GlobalMeanShiftBaseline().fit(train_corrupted)
    pred_ms_corrupted_test = ms_corrupted.predict(test_ctrl_from_corrupted)

    ridge_corrupted = RidgeContextProbe(seed=42).fit(train_corrupted)
    pred_ridge_corrupted_test = ridge_corrupted.predict(
        test_ctrl_from_corrupted, drug_smiles=lap_smiles, concentration_um=lap_conc
    )

    # Exact bit-for-bit equality proves zero test leakage into mean-delta, PCA, or Ridge
    assert np.array_equal(ms_clean.mean_delta_global_, ms_corrupted.mean_delta_global_)
    assert np.array_equal(pred_ms_clean, pred_ms_corrupted_test)

    assert ridge_clean.pca_ is not None and ridge_corrupted.pca_ is not None
    assert ridge_clean.ridge_ is not None and ridge_corrupted.ridge_ is not None
    assert np.array_equal(ridge_clean.pca_.components_, ridge_corrupted.pca_.components_)
    assert np.array_equal(ridge_clean.ridge_.coef_, ridge_corrupted.ridge_.coef_)
    assert np.array_equal(ridge_clean.ridge_.intercept_, ridge_corrupted.ridge_.intercept_)
    assert np.array_equal(pred_ridge_clean, pred_ridge_corrupted_test)

    # 3. strict_disjoint=True rejects accidental evaluation on training cells
    leaked_train_ctrl = train_clean[train_clean.obs["perturbation_type"] == "control"].copy()
    id_fitted = IdentityBaseline().fit(train_clean)

    with pytest.raises(ValueError, match="leakage"):
        id_fitted.predict(leaked_train_ctrl, strict_disjoint=True)
    with pytest.raises(ValueError, match="leakage"):
        ms_clean.predict(leaked_train_ctrl, strict_disjoint=True)
    with pytest.raises(ValueError, match="leakage"):
        ridge_clean.predict(
            leaked_train_ctrl,
            drug_smiles=lap_smiles,
            concentration_um=lap_conc,
            strict_disjoint=True,
        )

    # 4. strict_disjoint_patients=True rejects same-donor holdouts when required
    pc9_all_ctrl = mock_adata[
        (mock_adata.obs["patient_or_line_id"] == "PC9")
        & (mock_adata.obs["perturbation_type"] == "control")
    ]
    pc9_holdout_cell = pc9_all_ctrl[:1].copy()
    train_without_one_pc9 = mock_adata[
        mock_adata.obs["patient_or_line_id"].isin(["PC9", "A549"])
        & (mock_adata.obs_names != pc9_holdout_cell.obs_names[0])
    ].copy()
    ms_sub = GlobalMeanShiftBaseline().fit(train_without_one_pc9)
    with pytest.raises(ValueError, match="patient_or_line_id"):
        ms_sub.predict(pc9_holdout_cell, strict_disjoint=True, strict_disjoint_patients=True)


def test_tier3_malignant_purity_enforced_by_baselines(mock_adata: ad.AnnData) -> None:
    """Baselines reject Tier 3 biopsies containing unconfirmed malignant cells."""
    bad_tier3 = mock_adata.copy()
    tier3_idx = bad_tier3.obs.index[bad_tier3.obs["tier"] == "tier3_clinical_biopsy"][0]
    bad_tier3.obs.loc[tier3_idx, "is_malignant_confirmed"] = False

    for baseline in (IdentityBaseline(), GlobalMeanShiftBaseline(), RidgeContextProbe()):
        with pytest.raises(SchemaValidationError, match="Tier 3"):
            baseline.fit(bad_tier3)
