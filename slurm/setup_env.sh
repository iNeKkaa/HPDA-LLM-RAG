#!/bin/bash
# One-time environment setup on FT3 (same layout as the AI-HPC lab).
# Run it from the repository root on a login node.
set -e
module purge
module load python/3.10.8

# HOME quota is small (20 GB): keep pip and Hugging Face caches in $STORE
export PIP_CACHE_DIR="$STORE/pip_cache"
export HF_HOME="$STORE/hf_cache"

python -m venv "$STORE/rag_venv"
source "$STORE/rag_venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
