#!/bin/bash
# One-time environment setup on FT3 (same layout as the AI-HPC lab).
set -e
module purge
module load python/3.10.8
python -m venv "$STORE/rag_venv"
source "$STORE/rag_venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
