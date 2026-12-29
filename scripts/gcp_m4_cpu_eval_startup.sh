#!/usr/bin/env bash
# Ephemeral CPU-only GCE startup script to evaluate all 10 cached multi-tier conditions
# (5 harmonized .h5ad shards + 40 CellGemma rollout groups + 5 Tahoe-x1-3B .npy shards in GCS)
# and self-delete immediately upon completion.
set -euo pipefail

export PATH="/root/.local/bin:/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export DEBIAN_FRONTEND=noninteractive
export HOME="/root"

GCS_BUCKET="gs://persister-bench-scbasecount-505915"
LOG_FILE="/var/log/persister_m4_eval.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== [PersisterBench 10-Condition Cached Evaluation Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)] ==="

VM_NAME="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name)"
VM_ZONE_FULL="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone)"
VM_ZONE="${VM_ZONE_FULL##*/}"
PROJECT_ID="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/project/project-id)"

cleanup_and_self_delete() {
  rc=$?
  echo "=== [PersisterBench 10-Condition Evaluation Exiting (rc=${rc}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)] ==="
  gcloud storage cp "$LOG_FILE" "${GCS_BUCKET}/logs/${VM_NAME}.log" --quiet || true
  echo "Self-deleting ephemeral CPU VM ${VM_NAME} in ${VM_ZONE}..."
  gcloud compute instances delete "$VM_NAME" --zone="$VM_ZONE" --project="$PROJECT_ID" --quiet || shutdown -h now
}
trap cleanup_and_self_delete EXIT

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:/snap/bin:$PATH"

mkdir -p /opt/persister_bench
gcloud storage cp "${GCS_BUCKET}/code/persister_bench_src.tar.gz" /tmp/persister_bench_src.tar.gz --quiet
tar -xzf /tmp/persister_bench_src.tar.gz -C /opt/persister_bench
cd /opt/persister_bench

uv sync --no-dev
uv run --no-dev python -u scripts/gcp_m4_multitier_sweep.py \
  --gcs-bucket "${GCS_BUCKET}" \
  --work-dir /tmp/persister_m4 \
  --n-rollouts 8 \
  --run-remote-pipeline

echo "=== Completed All 10 Multi-Tier Conditions & Figures! ==="
