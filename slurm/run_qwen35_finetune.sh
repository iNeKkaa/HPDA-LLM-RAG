#!/bin/bash
# Chaîne directe Phase 3 fine-tuning LoRA Qwen3.5 (une seule attente en file 2×A100) :
#   1. entraînement complet N=4000 sur NVMe local + fusion directe dans gptq-squad ;
#   2. évaluation vLLM fusionné + LoRA dynamique dans results/finetune_qwen35.jsonl.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs

J_4K=$(sbatch --parsable --job-name=q35-ft4k --time=06:00:00 \
    --export=ALL,N=4000 slurm/finetune_qwen35.slurm)

J_EV=$(sbatch --parsable --job-name=q35-ev-lora \
    --dependency=afterok:$J_4K \
    --export=ALL,N=4000 slurm/eval_lora_qwen35.slurm)

echo "Jobs fine-tuning soumis :"
echo "  q35-ft4k    : $J_4K"
echo "  q35-ev-lora : $J_EV (après $J_4K)"
