#!/bin/bash
# Chaîne directe Phase 3 fine-tuning LoRA Qwen3.5 (mêmes réglages que le fine-tuning de Qwen4, N=1000) :
#   1. entraînement N=1000 sur NVMe local (~1h30) + fusion directe dans gptq-squad ;
#   2. évaluation vLLM fusionné + LoRA dynamique dans results/finetune_qwen35.jsonl.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs

J_1K=$(sbatch --parsable --job-name=q35-ft1k --time=03:00:00 \
    --export=ALL,N=1000 slurm/finetune_qwen35.slurm)

J_EV=$(sbatch --parsable --job-name=q35-ev-lora \
    --dependency=afterok:$J_1K \
    --export=ALL,N=1000 slurm/eval_lora_qwen35.slurm)

echo "Jobs fine-tuning soumis :"
echo "  q35-ft1k    : $J_1K"
echo "  q35-ev-lora : $J_EV (après $J_1K)"
