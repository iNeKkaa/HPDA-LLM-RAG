#!/bin/bash
# Installation unique de l'environnement sur FT3 (même organisation que le TP AI-HPC).
# À lancer depuis la racine du dépôt sur un nœud de connexion.
set -e
module purge
module load python/3.10.8

# Le quota du HOME est petit (20 Go) : garder les caches pip et Hugging Face dans $STORE
export PIP_CACHE_DIR="$STORE/pip_cache"
export HF_HOME="$STORE/hf_cache"

python -m venv "$STORE/rag_venv"
source "$STORE/rag_venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
