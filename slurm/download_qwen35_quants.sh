#!/bin/bash
# Télécharge les checkpoints manquants sur le nœud de login puis soumet les 3 jobs Slurm associés.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
export HF_HOME="$STORE/hf_cache"
HF="$STORE/rag_venv/bin/hf"

for M in QuantTrio/Qwen3.5-35B-A3B-AWQ Qwen/Qwen3.5-35B-A3B-FP8 RedHatAI/Qwen3.5-35B-A3B-quantized.w8a8; do
    echo "=== Téléchargement $M ($(date)) ==="
    "$HF" download "$M"
done

echo "=== Soumission des 3 jobs extra ($(date)) ==="
./slurm/run_qwen35_quants.sh extra
