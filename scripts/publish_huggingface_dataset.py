# SPDX-License-Identifier: Apache-2.0
"""Stage and publish the Apache-2.0 PersisterBench dataset bundle to Hugging Face Hub.

Enforces three strict repository guardrails (`AGENTS.md` Rules 1 & 2):
  1. **Local Memory Firewall:** Never stages or reads multi-megabyte `.h5ad` shards on a
     local workstation (`MAX_LOCAL_H5AD_BYTES = 5 MiB`). Full `.h5ad` cohort upload
     (`--mode full-cloud`) runs exclusively on an ephemeral Linux cloud VM streaming directly
     from GCS to Hugging Face Hub.
  2. **Apache-2.0 License Firewall:** Strictly blocks any files originating from
     `runners/plugin_arc_state/`, `academic_appendix_arc_state`, or `noncommercial_appendix`
     from entering the Apache-2.0 Hugging Face dataset bundle.
  3. **Schema & Frontmatter Verification:** Validates YAML frontmatter in `docs/DATASET_CARD.md`
     and validates every `.parquet` leaderboard via `validate_leaderboard_parquet` prior to upload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from persister_bench.schema import validate_leaderboard_parquet

MAX_LOCAL_H5AD_BYTES: int = 5 * 1024 * 1024  # 5 MiB local safety ceiling (AGENTS.md Rule 1)
FORBIDDEN_NONCOMMERCIAL_TOKENS: tuple[str, ...] = (
    "arc_state",
    "plugin_arc_state",
    "noncommercial",
    "academic_appendix",
)

GCS_HARMONIZED_SHARDS: tuple[str, ...] = (
    "tier1_gse302284_nsclc_osimertinib_dtp.h5ad",
    "tier1_gse291678_tnbc_clonmapper_doxorubicin.h5ad",
    "tier1_gse303284_nsclc_krt17_osimertinib_dtpc.h5ad",
    "tier1_gse324655_melanoma_clonmapper_dtp.h5ad",
    "tier2_gse229617_reh_evercode_drug_screen.h5ad",
    "tier2_figshare10298696_mixseq_chemical.h5ad",
    "tier2_figshare10298696_mixseq_expt10_oncology.h5ad",
    "tier3_gse116237_rambow_melanoma_mrd.h5ad",
    "tier3_gse307398_crc_paired_clinical_biopsies.h5ad",
)


@dataclass(frozen=True)
class StagedReleaseBundle:
    """Summary of a validated Apache-2.0 Hugging Face dataset staging directory."""

    staging_dir: Path
    manifest_path: Path
    total_files: int
    total_bytes: int
    parquet_count: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset_card_frontmatter(card_path: Path) -> dict[str, Any]:
    """Parse and validate Hugging Face YAML frontmatter on `docs/DATASET_CARD.md`."""
    text = card_path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"{card_path} must start with Hugging Face YAML frontmatter ('---').")
    end_idx = text.find("\n---\n", 4)
    if end_idx == -1:
        raise ValueError(f"{card_path} is missing closing YAML frontmatter delimiter ('---').")

    frontmatter = yaml.safe_load(text[4:end_idx])
    if not isinstance(frontmatter, dict):
        raise ValueError(f"{card_path} YAML frontmatter must parse to a mapping.")
    if frontmatter.get("license") != "apache-2.0":
        raise ValueError(
            f"Expected Apache-2.0 dataset card license ('apache-2.0'), got "
            f"{frontmatter.get('license')!r}."
        )
    if not frontmatter.get("configs"):
        raise ValueError(f"{card_path} frontmatter must define at least one dataset config.")
    return frontmatter


def assert_apache2_clean_path(rel_or_abs_path: Path) -> None:
    """Raise ValueError if a path belongs to the isolated non-commercial Arc STATE appendix."""
    lowered = str(rel_or_abs_path).replace("\\", "/").lower()
    for token in FORBIDDEN_NONCOMMERCIAL_TOKENS:
        if token in lowered:
            raise ValueError(
                f"Apache-2.0 License Firewall blocked non-commercial artifact {rel_or_abs_path} "
                f"(matched forbidden token {token!r})."
            )


def stage_lightweight_hf_bundle(
    repo_root: Path,
    staging_dir: Path,
    *,
    extra_paths: Sequence[Path] = (),
) -> StagedReleaseBundle:
    """Stage the lightweight Apache-2.0 Hugging Face bundle (card, leaderboards, figures, configs).

    Enforces `MAX_LOCAL_H5AD_BYTES` on any `.h5ad` file and validates every `.parquet` file.
    """
    card_path = repo_root / "docs" / "DATASET_CARD.md"
    if not card_path.exists():
        raise FileNotFoundError(f"Missing dataset card at {card_path}.")
    frontmatter = verify_dataset_card_frontmatter(card_path)

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    copy_pairs: list[tuple[Path, Path]] = [(card_path, staging_dir / "README.md")]
    license_path = repo_root / "LICENSE"
    if license_path.exists():
        copy_pairs.append((license_path, staging_dir / "LICENSE"))

    # Primary Apache-2.0 leaderboards ONLY (reports/leaderboards/, never academic_appendix_*)
    lb_dir = repo_root / "reports" / "leaderboards"
    parquet_count = 0
    if lb_dir.exists():
        for pq_path in sorted(lb_dir.glob("*.parquet")):
            assert_apache2_clean_path(pq_path.relative_to(repo_root))
            df = pl.read_parquet(pq_path)
            validate_leaderboard_parquet(df)
            # Double-check no non-commercial Arc STATE model names leaked into Apache-2.0 Parquets
            for model_name in df["model_name"].unique().to_list():
                low_m = str(model_name).lower()
                if "arc-se" in low_m or "arc-st" in low_m or "arc_state" in low_m:
                    raise ValueError(
                        f"Apache-2.0 License Firewall blocked non-commercial model row "
                        f"{model_name!r} inside {pq_path}."
                    )
            copy_pairs.append((pq_path, staging_dir / "leaderboards" / pq_path.name))
            parquet_count += 1
        for js_path in sorted(lb_dir.glob("*.json")):
            assert_apache2_clean_path(js_path.relative_to(repo_root))
            copy_pairs.append((js_path, staging_dir / "leaderboards" / js_path.name))

    if parquet_count == 0:
        raise FileNotFoundError(f"No validated .parquet leaderboards found under {lb_dir}.")

    # Publication figures (PNG + SVG + GIF) & standalone interactive HTML explainer
    fig_dir = repo_root / "reports" / "figures"
    if fig_dir.exists():
        for fig_path in sorted(fig_dir.iterdir()):
            if fig_path.is_file() and fig_path.suffix.lower() in {".png", ".svg", ".gif"}:
                assert_apache2_clean_path(fig_path.relative_to(repo_root))
                copy_pairs.append((fig_path, staging_dir / "figures" / fig_path.name))

    interactive_html = repo_root / "docs" / "interactive_explainer.html"
    if interactive_html.exists():
        assert_apache2_clean_path(interactive_html.relative_to(repo_root))
        copy_pairs.append((interactive_html, staging_dir / "figures" / interactive_html.name))

    # Audited dataset/panel manifests & split JSONs
    cfg_dir = repo_root / "configs"
    if cfg_dir.exists():
        for cfg_file in sorted(cfg_dir.rglob("*")):
            if cfg_file.is_file() and cfg_file.suffix.lower() in {".yaml", ".yml", ".json"}:
                rel_cfg = cfg_file.relative_to(repo_root)
                assert_apache2_clean_path(rel_cfg)
                copy_pairs.append((cfg_file, staging_dir / rel_cfg))

    # Synthetic 50-cell fixture (verify <= 5 MiB per AGENTS.md Rule 1)
    fixture_path = repo_root / "fixtures" / "mock_50cells_200genes.h5ad"
    if fixture_path.exists():
        copy_pairs.append((fixture_path, staging_dir / "fixtures" / fixture_path.name))

    for extra in extra_paths:
        assert_apache2_clean_path(extra)
        copy_pairs.append((extra, staging_dir / "extras" / extra.name))

    manifest_entries: list[dict[str, Any]] = []
    total_bytes = 0
    for src, dst in copy_pairs:
        assert_apache2_clean_path(src)
        assert_apache2_clean_path(dst.relative_to(staging_dir))
        size_bytes = src.stat().st_size
        if src.suffix.lower() == ".h5ad" and size_bytes > MAX_LOCAL_H5AD_BYTES:
            raise ValueError(
                f"AGENTS.md Rule 1 violation: refusing to stage {size_bytes}-byte .h5ad file "
                f"{src} locally (limit {MAX_LOCAL_H5AD_BYTES} bytes). Use --mode full-cloud on GCP."
            )
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        total_bytes += size_bytes
        manifest_entries.append(
            {
                "path": dst.relative_to(staging_dir).as_posix(),
                "bytes": size_bytes,
                "sha256": _sha256_file(dst),
            }
        )

    manifest_path = staging_dir / "release_manifest.json"
    manifest_payload = {
        "pretty_name": frontmatter.get("pretty_name", "PersisterBench"),
        "license": "Apache-2.0",
        "noncommercial_arc_state_excluded": True,
        "parquet_leaderboards_validated": parquet_count,
        "total_files": len(manifest_entries),
        "total_bytes": total_bytes,
        "files": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    return StagedReleaseBundle(
        staging_dir=staging_dir,
        manifest_path=manifest_path,
        total_files=len(manifest_entries),
        total_bytes=total_bytes,
        parquet_count=parquet_count,
    )


def upload_bundle_to_huggingface(
    staging_dir: Path,
    *,
    repo_id: str,
    token: str,
    private: bool = True,
    gcs_bucket: str | None = None,
    include_cloud_h5ad: bool = False,
) -> str:
    """Upload staged Apache-2.0 bundle (and optional cloud `.h5ad` shards) to Hugging Face Hub."""
    if not token or not token.startswith("hf_"):
        raise ValueError(
            "Missing valid Hugging Face Write token (expected HF_TOKEN starting with 'hf_')."
        )
    if include_cloud_h5ad and os.name == "nt":
        raise RuntimeError(
            "AGENTS.md Rule 1: --mode full-cloud must execute on an ephemeral Linux cloud VM, "
            "never on the local Windows workstation."
        )

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    resolved_repo_id = repo_id.strip() if repo_id else ""
    if "/" not in resolved_repo_id:
        hf_user = str(api.whoami()["name"])
        dataset_slug = resolved_repo_id or "PersisterBench"
        resolved_repo_id = f"{hf_user}/{dataset_slug}"

    api.create_repo(repo_id=resolved_repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=resolved_repo_id,
        repo_type="dataset",
        folder_path=str(staging_dir),
        commit_message="Upload Apache-2.0 PersisterBench leaderboards, figures, and dataset card",
    )

    if include_cloud_h5ad:
        if not gcs_bucket:
            raise ValueError("--gcs-bucket is required when --mode full-cloud is selected.")
        gcs_root = gcs_bucket.rstrip("/")
        tmp_dl_dir = staging_dir.parent / "_hf_cloud_shards"
        tmp_dl_dir.mkdir(parents=True, exist_ok=True)
        for shard_name in GCS_HARMONIZED_SHARDS:
            assert_apache2_clean_path(Path(shard_name))
            local_shard = tmp_dl_dir / shard_name
            subprocess.run(
                [
                    "gcloud",
                    "storage",
                    "cp",
                    f"{gcs_root}/processed/{shard_name}",
                    str(local_shard),
                    "--quiet",
                ],
                check=True,
            )
            api.upload_file(
                path_or_fileobj=str(local_shard),
                path_in_repo=f"processed/{shard_name}",
                repo_id=resolved_repo_id,
                repo_type="dataset",
                commit_message=f"Stream harmonized shard processed/{shard_name} from GCS",
            )
            local_shard.unlink(missing_ok=True)

    return f"https://huggingface.co/datasets/{resolved_repo_id}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage and publish the Apache-2.0 PersisterBench dataset to Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        default="",
        help="Target Hugging Face dataset repo ID, e.g. '<username>/PersisterBench'.",
    )
    parser.add_argument(
        "--mode",
        choices=("lightweight", "full-cloud"),
        default="lightweight",
        help="'lightweight' uploads card/leaderboards/figures/configs (<2 MB); "
        "'full-cloud' also streams harmonized .h5ad shards on a Linux GCP VM.",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path(".hf_staging/persister_bench_apache2"),
        help="Local staging directory for pre-upload validation.",
    )
    parser.add_argument(
        "--gcs-bucket",
        default="gs://persister-bench-scbasecount-505915",
        help="GCS bucket holding processed/*.h5ad shards for --mode full-cloud.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create/publish repo as public (defaults to private=True for safe preview).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and stage the release bundle locally without contacting Hugging Face Hub.",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    bundle = stage_lightweight_hf_bundle(repo_root, args.staging_dir)
    print(
        f"[PersisterBench HF Stage OK] Staged {bundle.total_files} Apache-2.0 files "
        f"({bundle.total_bytes / 1024:.1f} KiB, {bundle.parquet_count} validated Parquets) "
        f"at {bundle.staging_dir}"
    )

    if args.dry_run:
        print(f"[Dry Run Complete] Manifest written to {bundle.manifest_path}")
        return 0

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        cache_tok = Path.home() / ".cache" / "huggingface" / "token"
        if cache_tok.is_file():
            token = cache_tok.read_text(encoding="utf-8").strip()
    url = upload_bundle_to_huggingface(
        bundle.staging_dir,
        repo_id=args.repo_id or "PersisterBench",
        token=token,
        private=not args.public,
        gcs_bucket=args.gcs_bucket,
        include_cloud_h5ad=(args.mode == "full-cloud"),
    )
    print(f"[PersisterBench HF Upload Complete] {url} (private={not args.public})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
