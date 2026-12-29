#!/usr/bin/env bash
# Ephemeral GCP NVIDIA L4 startup script for the isolated Non-Commercial ArcInstitute/state
# Academic Appendix (`SE-600M` + `ST-SE-Tahoe`). Writes strictly under
# `gs://persister-bench-scbasecount-505915/noncommercial_appendix/arc_state/` and self-deletes.
set -euo pipefail

export PATH="/root/.local/bin:/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export DEBIAN_FRONTEND=noninteractive
export HOME="/root"

GCS_BUCKET="gs://persister-bench-scbasecount-505915"
LOG_FILE="/var/log/persister_arc_state.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== [PersisterBench Isolated Arc STATE Academic Appendix Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)] ==="

VM_NAME="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name)"
VM_ZONE_FULL="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone)"
VM_ZONE="${VM_ZONE_FULL##*/}"
PROJECT_ID="$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/project/project-id)"

cleanup_and_self_delete() {
  rc=$?
  echo "=== [PersisterBench Arc STATE Appendix Exiting (rc=${rc}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)] ==="
  gcloud storage cp "$LOG_FILE" "${GCS_BUCKET}/logs/${VM_NAME}.log" --quiet || true
  echo "Self-deleting ephemeral GPU VM ${VM_NAME} in ${VM_ZONE}..."
  gcloud compute instances delete "$VM_NAME" --zone="$VM_ZONE" --project="$PROJECT_ID" --quiet || shutdown -h now
}
trap cleanup_and_self_delete EXIT

nvidia-smi

apt-get -o DPkg::Lock::Timeout=180 update -qq
apt-get -o DPkg::Lock::Timeout=180 install -y -qq ca-certificates curl git build-essential

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:/snap/bin:$PATH"

echo "=== Installing isolated arc-state CLI tool (Python 3.11) ==="
if uv tool install --python 3.11 arc-state --with "huggingface_hub>=0.27.0"; then
  STATE_BIN="/root/.local/bin/state"
  STATE_PY="/root/.local/share/uv/tools/arc-state/bin/python"
else
  echo "[Fallback] Installing arc-state from GitHub main in isolated /opt/arc_state_venv..."
  uv venv --python 3.11 /opt/arc_state_venv
  uv pip install --python /opt/arc_state_venv/bin/python "git+https://github.com/ArcInstitute/state.git" "huggingface_hub>=0.27.0"
  STATE_BIN="/opt/arc_state_venv/bin/state"
  STATE_PY="/opt/arc_state_venv/bin/python"
fi

"$STATE_BIN" --help

mkdir -p /opt/persister_bench
gcloud storage cp "${GCS_BUCKET}/code/persister_bench_src.tar.gz" /tmp/persister_bench_src.tar.gz --quiet
tar -xzf /tmp/persister_bench_src.tar.gz -C /opt/persister_bench
cd /opt/persister_bench

echo "=== Syncing isolated Apache-2.0 root uv environment ==="
uv sync --python 3.11 --no-dev

gcloud storage cp "$LOG_FILE" "${GCS_BUCKET}/logs/${VM_NAME}_progress.log" --quiet || true

echo "=== Running isolated Arc STATE 9-cohort multi-tier evaluation ==="
uv run --python 3.11 --no-dev python -u runners/plugin_arc_state/gcp_run_state.py \
  --gcs-bucket "${GCS_BUCKET}" \
  --work-dir /tmp/persister_arc_state \
  --state-bin "${STATE_BIN}" \
  --state-tool-python "${STATE_PY}" \
  --n-rollouts 8 \
  --run-remote-pipeline

echo "=== Completed Isolated Arc STATE Appendix Sweep! ==="
