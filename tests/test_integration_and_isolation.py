"""End-to-end Milestone 1 pipeline and dependency/license firewall tests."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import anndata as ad

from persister_bench.adapters import (
    MeanDeltaGlobalArtifact,
    PerturbationSpec,
    build_subcluster_mixture_prompts,
    validate_cellgemma_prompt,
)
from persister_bench.baselines import (
    GlobalMeanShiftBaseline,
    IdentityBaseline,
    RidgeContextProbe,
)
from persister_bench.metrics import (
    evaluate_celleval,
    evaluate_distributional_metrics,
    evaluate_pharmacology_metrics,
)
from persister_bench.schema import validate_anndata

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_ROOT_DEPS = {
    "transformers",
    "mosaicml-composer",
    "llm-foundry",
    "flash-attn",
    "arc-state",
    "state",
    "torch",
}
FORBIDDEN_IMPORTS = {
    "arc_state",
    "state",
    "transformers",
    "composer",
    "flash_attn",
}


def test_pyproject_dependency_firewall() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert data["project"]["license"]["text"] == "Apache-2.0"

    raw_deps = list(data["project"].get("dependencies", []))
    for group_deps in data.get("dependency-groups", {}).values():
        raw_deps.extend(group_deps)

    dep_names = {
        d.split(">=")[0].split("==")[0].split("<")[0].split("[")[0].strip().lower()
        for d in raw_deps
    }
    leaked = dep_names & FORBIDDEN_ROOT_DEPS
    assert not leaked, f"Forbidden model-specific dependencies in root pyproject.toml: {leaked}"


def test_source_tree_import_and_license_firewall() -> None:
    src_root = REPO_ROOT / "src" / "persister_bench"
    py_files = list(src_root.rglob("*.py"))
    assert len(py_files) >= 10

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, (
                        f"Forbidden import {alias.name!r} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, (
                    f"Forbidden import from {node.module!r} in {py_file}"
                )


def test_end_to_end_milestone1_pipeline_on_mock_fixture(mock_adata: ad.AnnData) -> None:
    validate_anndata(mock_adata)

    # Disjoint donor/line split: train on A549, evaluate on held-out PC9 bimodal DTP condition
    train_adata = mock_adata[mock_adata.obs["patient_or_line_id"] == "A549"].copy()
    test_ctrl = mock_adata[mock_adata.obs["sample_id"] == "PC9_ctrl_d0"].copy()
    test_true = mock_adata[mock_adata.obs["sample_id"] == "PC9_osi_d7"].copy()

    # 1. Fit & predict all three mandatory baselines
    ident = IdentityBaseline().fit(train_adata)
    mean_shift = GlobalMeanShiftBaseline().fit(train_adata)
    ridge = RidgeContextProbe(alpha=10.0).fit(train_adata)

    osi_smiles = str(test_true.obs["drug_smiles"].iloc[0])
    osi_conc = float(test_true.obs["concentration_um"].iloc[0])

    preds = {
        "Identity": ident.predict(test_ctrl),
        "GlobalMeanShift": mean_shift.predict(test_ctrl),
        "RidgeContextProbe": ridge.predict(
            test_ctrl, drug_smiles=osi_smiles, concentration_um=osi_conc
        ),
    }

    # 2. Build CellGemma subcluster-mixture prompts paired with GlobalMeanShift delta dict
    delta_artifact = MeanDeltaGlobalArtifact(
        decoder_name="tahoe",
        gene_deltas=mean_shift.to_gene_delta_dict(),
    )
    pert_spec = PerturbationSpec.from_obs(test_true)
    bundle = build_subcluster_mixture_prompts(
        test_ctrl,
        pert_spec,
        delta_artifact,
        decoder_name="tahoe",
    )
    assert len(bundle.subcluster_prompts) == 2
    for sp_item in bundle.subcluster_prompts:
        validate_cellgemma_prompt(sp_item.prompt)

    # 3. Evaluate all 3 mandatory baselines across all 3 evaluation pillars
    y_true_mat = test_true.layers["log1p_norm"].toarray()
    y_ctrl_mat = test_ctrl.layers["log1p_norm"].toarray()

    for model_name, y_pred in preds.items():
        assert y_pred.shape == (test_ctrl.n_obs, test_ctrl.n_vars)
        dist_res = evaluate_distributional_metrics(test_true, y_pred, test_ctrl)
        pharm_res = evaluate_pharmacology_metrics(test_true, y_pred, test_ctrl)
        ce_res = evaluate_celleval(y_pred, y_true_mat, y_ctrl_mat, adata_obs_context=test_true)
        assert dist_res.rbf_mmd >= 0.0, model_name
        assert dist_res.sliced_wasserstein2 >= 0.0, model_name
        assert set(pharm_res.surfaceome_precision_at_k.keys()) == {10, 25, 50}, model_name
        assert ce_res.backend == "stub_native", model_name
