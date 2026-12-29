#!/usr/bin/env bash
# Ephemeral GCP L4 GPU startup script for PersisterBench Milestone 4 Multi-Tier Sweep.
# Uploads logs & artifacts incrementally to GCS and self-deletes the VM upon exit.
set -euo pipefail

export PATH="/root/.local/bin:/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export DEBIAN_FRONTEND=noninteractive
export HOME="/root"

GCS_BUCKET="gs://persister-bench-scbasecount-505915"
LOG_FILE="/var/log/persister_m4.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== [PersisterBench Milestone 4 Multi-Tier Sweep Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)] ==="

VM_NAME="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name)"
VM_ZONE_FULL="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone)"
VM_ZONE="${VM_ZONE_FULL##*/}"
PROJECT_ID="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/project/project-id)"

cleanup_and_self_delete() {
  rc=$?
  echo "=== [PersisterBench Milestone 4 Exiting (rc=${rc}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)] ==="
  gcloud storage cp "$LOG_FILE" "${GCS_BUCKET}/logs/${VM_NAME}.log" --quiet || true
  echo "Self-deleting ephemeral GPU VM ${VM_NAME} in ${VM_ZONE}..."
  gcloud compute instances delete "$VM_NAME" --zone="$VM_ZONE" --project="$PROJECT_ID" --quiet || shutdown -h now
}
trap cleanup_and_self_delete EXIT

nvidia-smi

if ! command -v docker >/dev/null 2>&1; then
  apt-get -o DPkg::Lock::Timeout=180 update -qq
  apt-get -o DPkg::Lock::Timeout=180 install -y -qq ca-certificates curl gnupg git docker.io
fi

if ! dpkg -s nvidia-container-toolkit >/dev/null 2>&1; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get -o DPkg::Lock::Timeout=180 update -qq
  apt-get -o DPkg::Lock::Timeout=180 install -y -qq nvidia-container-toolkit
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
fi

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:/snap/bin:$PATH"

mkdir -p /opt/persister_bench
gcloud storage cp "${GCS_BUCKET}/code/persister_bench_src.tar.gz" /tmp/persister_bench_src.tar.gz --quiet
tar -xzf /tmp/persister_bench_src.tar.gz -C /opt/persister_bench
cd /opt/persister_bench

echo "=== Syncing isolated root uv environment ==="
uv sync --python 3.11 --no-dev

echo "=== Syncing isolated CellGemma runner uv environment (Python 3.11) ==="
uv sync --python 3.11 --project runners/cellgemma --no-dev

echo "=== Running Milestone 4 Multi-Tier Sweep & Methods Ablations on NVIDIA L4 ==="
gcloud storage cp "$LOG_FILE" "${GCS_BUCKET}/logs/${VM_NAME}_progress.log" --quiet || true
uv run --python 3.11 --no-dev python -u scripts/gcp_m4_multitier_sweep.py \
  --gcs-bucket "${GCS_BUCKET}" \
  --work-dir /tmp/persister_m4 \
  --n-rollouts 8 \
  --run-remote-pipeline

echo "=== Completed Milestone 4 Sweep! Artifacts uploaded to ${GCS_BUCKET}/m4/ ==="
