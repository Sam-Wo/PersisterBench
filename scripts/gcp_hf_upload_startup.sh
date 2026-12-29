#!/usr/bin/env bash
# Ephemeral GCP CPU worker to stream harmonized Apache-2.0 PersisterBench `.h5ad` cohorts +
# leaderboards directly from GCS to a private Hugging Face Dataset repo without touching local RAM.
# Expects instance metadata keys: `hf-token` and `hf-repo-id` (and optional `hf-public=true`).
set -euo pipefail

export PATH="/root/.local/bin:/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export DEBIAN_FRONTEND=noninteractive
export HOME="/root"

GCS_BUCKET="gs://persister-bench-scbasecount-505915"
LOG_FILE="/var/log/persister_hf_upload.log"
exec > >(tee -a "$LOG_FILE") 2>&1

VM_NAME="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name)"
VM_ZONE_FULL="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone)"
VM_ZONE="${VM_ZONE_FULL##*/}"
PROJECT_ID="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/project/project-id)"

cleanup_and_self_delete() {
  rc=$?
  echo "=== [PersisterBench HF Cloud Streamer Exiting (rc=${rc}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)] ==="
  gcloud storage cp "$LOG_FILE" "${GCS_BUCKET}/logs/${VM_NAME}.log" --quiet || true
  gcloud compute instances delete "$VM_NAME" --zone="$VM_ZONE" --project="$PROJECT_ID" --quiet || shutdown -h now
}
trap cleanup_and_self_delete EXIT

HF_TOKEN_VAL="$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/hf-token)"
HF_REPO_ID="$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/hf-repo-id)"
HF_PUBLIC="$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/hf-public || echo 'false')"

apt-get -o DPkg::Lock::Timeout=180 update -qq
apt-get -o DPkg::Lock::Timeout=180 install -y -qq ca-certificates curl tar
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:$PATH"

mkdir -p /opt/persister_bench
gcloud storage cp "${GCS_BUCKET}/code/persister_bench_src.tar.gz" /tmp/persister_bench_src.tar.gz --quiet
tar -xzf /tmp/persister_bench_src.tar.gz -C /opt/persister_bench
cd /opt/persister_bench

# Pull latest Apache-2.0 leaderboards & figures from GCS
mkdir -p reports/leaderboards reports/figures
gcloud storage cp "${GCS_BUCKET}/m4/leaderboards/*" reports/leaderboards/ --quiet
gcloud storage cp "${GCS_BUCKET}/m4/figures/*" reports/figures/ --quiet

uv sync --python 3.11 --no-dev

EXTRA_FLAG=()
if [ "$HF_PUBLIC" = "true" ]; then
  EXTRA_FLAG+=(--public)
fi

HF_TOKEN="$HF_TOKEN_VAL" uv run --python 3.11 --no-dev --with "huggingface_hub>=0.27.0" python scripts/publish_huggingface_dataset.py \
  --repo-id "$HF_REPO_ID" \
  --mode full-cloud \
  --gcs-bucket "$GCS_BUCKET" \
  --staging-dir /tmp/hf_apache2_bundle \
  "${EXTRA_FLAG[@]}"
