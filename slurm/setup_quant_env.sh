#!/bin/bash
# Environnement dédié à la quantification maison de Qwen3.5 (llmcompressor) sur $LUSTRE,
# sans modifier $STORE/rag_venv ni consommer le quota d'inodes de $STORE.
# À lancer depuis le nœud de connexion : bash slurm/setup_quant_env.sh
set -e
module purge
module load python/3.10.8

export PIP_CACHE_DIR="$STORE/pip_cache"
export HF_HOME="$STORE/hf_cache"

python -m venv "$LUSTRE/quant_venv"
source "$LUSTRE/quant_venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install llmcompressor==0.14.0.1 datasets accelerate peft
python -c "import torch, transformers, compressed_tensors, llmcompressor; print('OK:', torch.__version__, transformers.__version__, compressed_tensors.__version__, llmcompressor.__version__)"
