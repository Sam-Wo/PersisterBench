# SPDX-License-Identifier: Apache-2.0
"""Milestone 3 static AST, TOML, YAML, Dockerfile, and functional invariant tests for cloud runners.

Runs 100% locally in milliseconds without downloading model weights, loading production `.h5ad`
files, or requiring `modal`, `torch`, `transformers`, `composer`, or `arc_state` in root `.venv`.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from persister_bench.adapters.cellgemma_prep import (
    CELLGEMMA_PREAMBLE,
    PerturbationSpec,
    format_cellgemma_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNERS_ROOT = REPO_ROOT / "runners"

MODAL_RUNNER_PATHS: tuple[Path, ...] = (
    RUNNERS_ROOT / "cellgemma" / "modal_infer.py",
    RUNNERS_ROOT / "tahoex1" / "modal_extract_embeddings.py",
    RUNNERS_ROOT / "plugin_arc_state" / "modal_run_state.py",
)


def _load_runner_module(module_name: str, file_path: Path) -> ModuleType:
    """Dynamically load an isolated runner Python module without mutating global package state."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _collect_top_level_int_constants(tree: ast.Module) -> dict[str, int]:
    """Extract top-level integer constant assignments (e.g., `TIMEOUT_SECONDS: int = 3600`)."""
    constants: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, int) and not isinstance(node.value.value, bool):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = node.value.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, int)
            and not isinstance(node.value.value, bool)
        ):
            constants[node.target.id] = node.value.value
    return constants


def _resolve_int_expr(expr: ast.AST, constants: dict[str, int]) -> int | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int):
        return int(expr.value)
    if isinstance(expr, ast.Name) and expr.id in constants:
        return constants[expr.id]
    return None


def test_all_runner_python_scripts_parse_with_ast() -> None:
    py_files = sorted(RUNNERS_ROOT.rglob("*.py"))
    assert set(MODAL_RUNNER_PATHS).issubset(set(py_files))

    for py_path in py_files:
        source = py_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_path))
        assert isinstance(tree, ast.Module)


@pytest.mark.parametrize("script_path", MODAL_RUNNER_PATHS)
def test_every_modal_script_enforces_timeout_3600_volume_and_incremental_commit(
    script_path: Path,
) -> None:
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    constants = _collect_top_level_int_constants(tree)

    # 1. Verify `@app.function(..., timeout=3600, volumes={...})` decorator AST
    found_modal_fn_with_timeout_3600 = False
    found_volumes_kwarg = False
    found_volume_commit_call = False
    found_persistent_volume_from_name = False

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "function"
                ):
                    for kw in dec.keywords:
                        if kw.arg == "timeout":
                            resolved = _resolve_int_expr(kw.value, constants)
                            assert resolved == 3600, (
                                f"{script_path.name} @app.function timeout must be 3600, "
                                f"got {resolved!r}"
                            )
                            found_modal_fn_with_timeout_3600 = True
                        elif kw.arg == "volumes":
                            found_volumes_kwarg = True

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "commit":
                found_volume_commit_call = True
            if node.func.attr == "from_name":
                for kw in node.keywords:
                    if (
                        kw.arg == "create_if_missing"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        found_persistent_volume_from_name = True

    assert found_modal_fn_with_timeout_3600, (
        f"{script_path} is missing @app.function(..., timeout=3600)"
    )
    assert found_volumes_kwarg, f"{script_path} is missing @app.function(..., volumes=...)"
    assert found_persistent_volume_from_name, (
        f"{script_path} must declare modal.Volume.from_name(..., create_if_missing=True)"
    )
    assert found_volume_commit_call, (
        f"{script_path} must call volume.commit() for incremental checkpoint persistence"
    )
    assert "/vol/persister_bench" in source
    assert "checkpoints" in source
    assert ".done.json" in source


def test_cellgemma_pyproject_toml_dependencies_and_apache_license() -> None:
    pyproject_path = RUNNERS_ROOT / "cellgemma" / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    project = data["project"]
    assert project["requires-python"] == ">=3.11"
    assert project["license"]["text"] == "Apache-2.0"

    deps_raw = list(project["dependencies"])
    expected_min_specs = {
        "transformers": ">=4.48.0",
        "accelerate": ">=1.2.0",
        "torch": ">=2.5.0",
        "safetensors": ">=0.4.5",
        "modal": ">=0.73.0",
        "anndata": ">=0.10.8",
        "numpy": ">=1.26.0",
        "scipy": ">=1.13.0",
        "polars": ">=1.0.0",
    }
    parsed_specs: dict[str, str] = {}
    for dep in deps_raw:
        for pkg in expected_min_specs:
            if dep.startswith(f"{pkg}>="):
                parsed_specs[pkg] = dep[len(pkg) :]

    assert parsed_specs == expected_min_specs


def test_cellgemma_modal_infer_ast_and_functional_invariants() -> None:
    infer_path = RUNNERS_ROOT / "cellgemma" / "modal_infer.py"
    source = infer_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(infer_path))
    constants = _collect_top_level_int_constants(tree)

    # Verify AST keyword arguments on tokenizer(...) and model.generate(...)
    found_add_special_tokens_false = False
    found_do_sample_true = False
    found_temp_07 = False
    found_max_new_tokens_8192 = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg == "add_special_tokens"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False
                ):
                    found_add_special_tokens_false = True
                elif (
                    kw.arg == "do_sample"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    found_do_sample_true = True
                elif (
                    kw.arg == "temperature"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == 0.7
                ):
                    found_temp_07 = True
                elif kw.arg == "max_new_tokens":
                    if _resolve_int_expr(kw.value, constants) == 8192:
                        found_max_new_tokens_8192 = True

    assert found_add_special_tokens_false
    assert found_do_sample_true
    assert found_temp_07
    assert found_max_new_tokens_8192
    assert constants.get("N_ROLLOUTS_DEFAULT") == 16

    # Functional tests against pure-Python helpers inside modal_infer.py (no torch/modal needed)
    mod = _load_runner_module("_test_cellgemma_modal_infer", infer_path)
    assert mod.N_ROLLOUTS_DEFAULT == 16
    assert mod.TEMPERATURE_DEFAULT == 0.7
    assert mod.MAX_NEW_TOKENS_DEFAULT == 8192

    valid_prompt = format_cellgemma_prompt(
        perturbation=PerturbationSpec(
            perturbation_type="small_molecule",
            drug_name="imatinib",
            drug_smiles="Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
            concentration_um=0.5,
        ),
        source_genes=("EGFR", "TACSTD2", "VIM"),
        mean_global_genes=("EGFR", "CDKN1A", "TACSTD2"),
    )
    mod.verify_cellgemma_prompt_invariants(valid_prompt)

    # Reject forbidden `<|think|>`, system prompt, or Ensembl gene IDs
    with pytest.raises(ValueError, match="Thinking tag"):
        mod.verify_cellgemma_prompt_invariants(
            valid_prompt.replace("Target: ", "<|think|>Target: ")
        )
    with pytest.raises(ValueError, match="System prompts"):
        mod.verify_cellgemma_prompt_invariants("<|turn>system\nYou are helpful\n" + valid_prompt)
    with pytest.raises(ValueError, match="Ensembl"):
        bad_ensg = valid_prompt.replace("Source: EGFR", "Source: ENSG00000146648")
        mod.verify_cellgemma_prompt_invariants(bad_ensg)
    with pytest.raises(ValueError, match="CELLGEMMA_PREAMBLE"):
        bad_order = valid_prompt.replace(CELLGEMMA_PREAMBLE, "Wrong preamble")
        mod.verify_cellgemma_prompt_invariants(bad_order)

    # Reject mismatched ExpressionDecoder vs mean_delta_global.json
    deltas = mod.verify_decoder_and_mean_delta_pairing(
        {"decoder_name": "tahoe", "gene_deltas": {"EGFR": -0.25, "TACSTD2": 0.6}},
        active_decoder_name="tahoe",
        bundle_decoder_name="tahoe",
    )
    assert deltas["TACSTD2"] == 0.6
    with pytest.raises(ValueError, match="ExpressionDecoder mismatch"):
        mod.verify_decoder_and_mean_delta_pairing(
            {"decoder_name": "sciplex", "gene_deltas": {"EGFR": -0.25}},
            active_decoder_name="tahoe",
            bundle_decoder_name="tahoe",
        )

    # Verify duplicate leading <bos> guard (`input_ids[0, 0] == bos` and `input_ids[0, 1] != bos`)
    class _MockTokenizerGood:
        bos_token_id = 2

        def __call__(
            self, text: str, *, return_tensors: str, add_special_tokens: bool
        ) -> dict[str, Any]:
            assert return_tensors == "pt"
            assert add_special_tokens is False
            assert text.startswith("<bos><|turn>user\n")
            return {"input_ids": [[2, 105, 230, 410]]}

    class _MockTokenizerDupBos:
        bos_token_id = 2

        def __call__(
            self, text: str, *, return_tensors: str, add_special_tokens: bool
        ) -> dict[str, Any]:
            return {"input_ids": [[2, 2, 105, 230]]}

    encoded_ok = mod.tokenize_and_verify_bos_boundary(valid_prompt, _MockTokenizerGood())
    assert encoded_ok["input_ids"][0][0] == 2
    with pytest.raises(ValueError, match="Duplicate leading <bos>"):
        mod.tokenize_and_verify_bos_boundary(valid_prompt, _MockTokenizerDupBos())


def test_tahoex1_dockerfile_modal_and_skypilot_hygiene() -> None:
    dockerfile_path = RUNNERS_ROOT / "tahoex1" / "Dockerfile"
    dockerfile_text = dockerfile_path.read_text(encoding="utf-8")
    assert "FROM ghcr.io/tahoebio/tahoe-x1:latest" in dockerfile_text
    assert "Apache-2.0" in dockerfile_text

    # Verify SkyPilot YAML configuration
    sky_path = RUNNERS_ROOT / "tahoex1" / "skypilot_tahoex1.yaml"
    sky_cfg = yaml.safe_load(sky_path.read_text(encoding="utf-8"))
    assert isinstance(sky_cfg, dict)

    resources = sky_cfg["resources"]
    assert resources["image_id"] == "docker:ghcr.io/tahoebio/tahoe-x1:latest"
    assert resources["use_spot"] is True
    assert set(resources["accelerators"].keys()) == {"A100-80GB", "L40S", "H100"}
    assert resources["autostop"]["down"] is True
    assert int(resources["autostop"]["idle_minutes"]) <= 15
    assert "/vol/persister_bench" in sky_cfg["file_mounts"]
    assert "3600" in sky_cfg["run"]
    assert "timeout" in sky_cfg["run"]

    # Verify Tahoe-x1 Modal extractor specification
    modal_tx_path = RUNNERS_ROOT / "tahoex1" / "modal_extract_embeddings.py"
    tx_source = modal_tx_path.read_text(encoding="utf-8")
    assert "ghcr.io/tahoebio/tahoe-x1:latest" in tx_source
    assert "tahoebio/Tahoe-x1" in tx_source
    assert '"3b"' in tx_source
    assert "return_gene_embeddings" in tx_source

    tx_mod = _load_runner_module("_test_tahoex1_modal", modal_tx_path)
    assert tx_mod.compute_chunk_ranges(5000, 2048) == [(0, 2048), (2048, 4096), (4096, 5000)]
    with pytest.raises(ValueError, match="unconfirmed non-malignant"):
        tx_mod.verify_tahoex1_obs_invariants(
            {"leakage_status", "tier", "is_malignant_confirmed"},
            tiers={"tier3_clinical_biopsy"},
            is_malignant_all_true=False,
        )


def test_arc_state_noncommercial_license_firewall_and_protocol() -> None:
    plugin_dir = RUNNERS_ROOT / "plugin_arc_state"
    pyproject_path = plugin_dir / "pyproject.toml"
    script_path = plugin_dir / "modal_run_state.py"
    readme_path = plugin_dir / "README.md"

    # 1. Verify TOML validity and explicit non-commercial firewall notices across all 3 files
    toml_raw = pyproject_path.read_text(encoding="utf-8")
    toml_data = tomllib.loads(toml_raw)
    assert toml_data["project"]["requires-python"] == ">=3.11"
    assert "NonCommercial" in toml_data["project"]["license"]["text"]

    for doc_path in (pyproject_path, script_path, readme_path):
        content_lower = doc_path.read_text(encoding="utf-8").lower()
        assert "non-commercial" in content_lower, f"Missing non-commercial notice in {doc_path}"
        assert "apache-2.0" in content_lower, f"Missing Apache-2.0 boundary notice in {doc_path}"
        assert ".h5ad" in content_lower and ".npy" in content_lower

    # 2. Verify SPEC.md Section 5.3 protocol in modal_run_state.py
    state_source = script_path.read_text(encoding="utf-8")
    assert "uv tool install arc-state" in state_source
    assert "preprocess_train" in state_source
    assert "--num_hvgs" in state_source
    assert "is_surfaceome" in state_source

    state_mod = _load_runner_module("_test_arc_state_modal", script_path)
    assert state_mod.validate_state_set_size(256) == 256
    assert state_mod.validate_state_set_size(512) == 512
    with pytest.raises(ValueError, match="256..512"):
        state_mod.validate_state_set_size(64)

    union_genes = state_mod.build_hvg_surfaceome_gene_union(
        ["VIM", "EGFR"],
        is_surfaceome_by_gene={"EGFR": True, "TACSTD2": True, "GAPDH": False},
        is_efflux_or_bypass_by_gene={"ABCB1": True, "VIM": False},
    )
    assert union_genes == ("VIM", "EGFR", "TACSTD2", "ABCB1")

    pre_cmd = state_mod.build_state_preprocess_command(
        input_h5ad_path=Path("/vol/persister_bench/in.h5ad"),
        output_h5ad_path=Path("/vol/persister_bench/out.h5ad"),
    )
    assert pre_cmd[:3] == ["state", "tx", "preprocess_train"]
    assert "--num_hvgs" in pre_cmd and "2000" in pre_cmd

    infer_cmd = state_mod.build_state_infer_command(
        checkpoint_dir_or_hf="ArcInstitute/ST-Tahoe",
        input_h5ad_path=Path("/vol/persister_bench/in.h5ad"),
        output_h5ad_path=Path("/vol/persister_bench/pred.h5ad"),
        set_size=256,
    )
    assert infer_cmd[:3] == ["state", "tx", "infer"]
    assert "--set_size" in infer_cmd and "256" in infer_cmd

    # 3. Verify Apache-2.0 core `src/persister_bench/` and Apache-2.0 sibling runners have ZERO
    #    static or dynamic imports of `arc_state`, `state`, or `plugin_arc_state`
    apache_trees = (
        REPO_ROOT / "src" / "persister_bench",
        RUNNERS_ROOT / "cellgemma",
        RUNNERS_ROOT / "tahoex1",
    )
    forbidden_modules = {"arc_state", "state", "plugin_arc_state"}
    for tree_dir in apache_trees:
        for py_file in tree_dir.rglob("*.py"):
            py_text = py_file.read_text(encoding="utf-8")
            parsed = ast.parse(py_text, filename=str(py_file))
            for node in ast.walk(parsed):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden_modules, (
                            f"Forbidden import {alias.name!r} in {py_file}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    assert node.module.split(".")[0] not in forbidden_modules, (
                        f"Forbidden import from {node.module!r} in {py_file}"
                    )
                elif isinstance(node, ast.Call):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            assert arg.value.split(".")[0] not in {
                                "arc_state",
                                "plugin_arc_state",
                            }, f"Forbidden dynamic reference {arg.value!r} in {py_file}"


def test_remote_execution_guide_covers_beginner_windows_walkthrough() -> None:
    guide_path = REPO_ROOT / "docs" / "REMOTE_EXECUTION_GUIDE.md"
    assert guide_path.exists()
    guide_text = guide_path.read_text(encoding="utf-8")

    required_phrases = (
        "PowerShell",
        "uv tool install modal",
        "modal setup",
        "timeout=3600",
        "persister-bench-data",
        "tier2_gse229617_reh_evercode_drug_screen",
        "--dry-run",
        "runners/cellgemma/modal_infer.py",
        "runners/tahoex1/modal_extract_embeddings.py",
        "runners/plugin_arc_state/modal_run_state.py",
        "sky launch --autodown",
        "Identity",
        "Global Mean-Shift",
        "Linear Ridge",
    )
    for phrase in required_phrases:
        assert phrase in guide_text, (
            f"REMOTE_EXECUTION_GUIDE.md is missing required topic {phrase!r}"
        )
