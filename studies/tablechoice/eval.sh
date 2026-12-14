#!/bin/bash
set -euo pipefail
umask 077
export PATH=/opt/conda/bin:$PATH MACA_PATH=/opt/maca
libs=/opt/conda/lib/python3.12/site-packages
export LD_LIBRARY_PATH="/opt/maca/ompi/lib:/opt/maca/mxgpu_llvm/lib:$libs/z3/lib:$libs/torch/lib:$libs/torchaudio/lib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=0 VLLM_NO_USAGE_STATS=1 PYTHONPATH="$PWD"
export HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/cache/tmp"
mkdir -p "$TMPDIR"
timeout -k 15 1100 python -u heldout.py
