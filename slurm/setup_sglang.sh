#!/bin/bash
# Environnement séparé pour le serveur SGLang : il fixe ses propres versions de torch
# et de transformers, qui entrent en conflit avec celles de vLLM.
# SGLang 0.5.10 est la dernière version compilée pour torch 2.9.1 / CUDA 12.8
# (le pilote 570 de FT3 ne fait pas tourner les builds CUDA 13).
set -e
module purge
module load python/3.10.8
export PIP_CACHE_DIR="$STORE/pip_cache"
python -m venv "$STORE/sglang_venv"
source "$STORE/sglang_venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install "sglang==0.5.10"
