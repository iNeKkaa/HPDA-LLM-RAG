#!/bin/bash
# Separate environment for the SGLang server: it pins its own torch and
# transformers versions, which conflict with vLLM's.
# SGLang 0.5.10 is the last release built on torch 2.9.1 / CUDA 12.8
# (FT3 driver 570 does not run CUDA 13 builds).
set -e
module purge
module load python/3.10.8
export PIP_CACHE_DIR="$STORE/pip_cache"
python -m venv "$STORE/sglang_venv"
source "$STORE/sglang_venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install "sglang==0.5.10"
