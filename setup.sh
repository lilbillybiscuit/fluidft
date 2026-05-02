#!/usr/bin/env bash
# One-shot setup script for the fluidft portable bundle.
# Creates ./venv, installs the pinned dependency set used in the benchmarks,
# and registers fluidft in editable mode.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "${ROOT}"

PY="${PY:-python3}"
echo "[setup] using python: $(${PY} --version)"

if [ ! -d venv ]; then
    echo "[setup] creating venv ..."
    ${PY} -m venv venv
fi

# shellcheck source=/dev/null
source venv/bin/activate
python -m pip install -U pip wheel setuptools --quiet

echo "[setup] installing PyTorch 2.11.0+cu126 (CUDA 12.6 runtime) ..."
pip install --quiet \
    torch==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu126

echo "[setup] installing the rest of the dependency pin set ..."
pip install --quiet \
    transformers==5.7.0 \
    tokenizers==0.22.2 \
    huggingface_hub==1.8.0 \
    safetensors==0.7.0 \
    datasets==4.8.5 \
    pyarrow==24.0.0 \
    pandas==3.0.2 \
    numpy==2.4.4 \
    matplotlib==3.10.9 \
    pyyaml==6.0.3 \
    psutil==7.2.2 \
    nvidia-resiliency-ext==0.5.0 \
    torchft==0.1.1 \
    pytest==9.0.3

echo "[setup] installing fluidft package in editable mode ..."
pip install -e . --quiet --no-build-isolation || pip install -e . --quiet

echo "[setup] sanity check ..."
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'devices:', torch.cuda.device_count())"
python -c "import fluidft; print('fluidft module: OK')"

cat <<'EOF'

[setup] done. To use:
    source venv/bin/activate
    export PYTHONPATH="$PWD:$PYTHONPATH"

Then run one of:
    python -m pytest tests/fluidft/unit -x -q
    python benchmarks/peer_recovery/orchestrate.py
    python benchmarks/3way/orchestrate.py --frameworks fluidft,nvrx
EOF
