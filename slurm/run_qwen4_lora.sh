#!/bin/bash
# Mesure de Qwen4 fine-tuné (LoRA fusionné, puis Q4_K_M avec notre imatrix) dans les mêmes
# conditions que la quantification maison (config de référence, 195 questions), pour le
# comparer directement à llamacpp-qwen4-quant-imat (même quantification, sans fine-tuning).
# Le fichier vient de slurm/finetune.slurm.
# Utilisation : ./slurm/run_qwen4_lora.sh <N> [id du job de fine-tuning, pour attendre sa fin]
# Après coup : python -m rag.configs results/quant_qwen4.jsonl --ref llamacpp-qwen4-quant-imat
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
N=${1:?nombre d\'exemples du fine-tuning}
DEP=""; [ -n "$2" ] && DEP="--dependency=afterok:$2"

export HF_MODEL=Qwen/Qwen4-35B-A3B
export OUT=results/quant_qwen4.jsonl
export PIPELINE_ONLY=1
export EXTRA_ARGS="--cache-ram 0 --lazy-mode off"  # comme toutes les mesures Qwen4
GGUF="maison/Qwen4-35B-A3B-lora-n$N-Q4_K_M-imat.gguf" TAG="llamacpp-qwen4-quant-lora-n$N" \
    sbatch --export=ALL --time=01:00:00 --job-name="q4-lora-eval" $DEP slurm/llamacpp.slurm
