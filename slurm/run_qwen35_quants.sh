#!/bin/bash
# Lance la comparaison des formats de poids sur les 3 configs finales de Qwen3.5-35B-A3B.
# Usage : ./slurm/run_qwen35_quants.sh [cached|extra|all]
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
MODE=${1:-all}

if [ "$MODE" = "cached" ] || [ "$MODE" = "all" ]; then
    # 1. GPTQ-Int4 (1x A100, référence déjà en cache)
    MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 TAG_PREFIX=q35-gptq-int4 TP=1 GPU_UTIL=0.85 \
        sbatch --export=ALL --job-name="q-gptq" slurm/quants_qwen35.slurm

    # 2. BF16 pur (2x A100, déjà en cache : mesure la perte exacte due à la quantification)
    MODEL=Qwen/Qwen3.5-35B-A3B TAG_PREFIX=q35-bf16-tp2 TP=2 GPU_UTIL=0.92 MAX_LEN=4096 \
        EXTRA_ARGS="--language-model-only --max-num-seqs 64" \
        sbatch --export=ALL --gres=gpu:a100:2 --cpus-per-task=64 --mem=128G --job-name="q-bf16" slurm/quants_qwen35.slurm
fi

if [ "$MODE" = "extra" ] || [ "$MODE" = "all" ]; then
    # 3. AWQ-Int4 (1x A100, comparaison directe 4-bit AWQ vs GPTQ)
    MODEL=QuantTrio/Qwen3.5-35B-A3B-AWQ TAG_PREFIX=q35-awq-int4 TP=1 GPU_UTIL=0.85 \
        sbatch --export=ALL --job-name="q-awq" slurm/quants_qwen35.slurm

    # 4. FP8 W8A16 (2x A100)
    MODEL=Qwen/Qwen3.5-35B-A3B-FP8 TAG_PREFIX=q35-fp8-tp2 TP=2 GPU_UTIL=0.85 \
        sbatch --export=ALL --gres=gpu:a100:2 --cpus-per-task=64 --mem=128G --job-name="q-fp8" slurm/quants_qwen35.slurm

    # 5. INT8 W8A8 natif (2x A100, Tensor Cores INT8 d'Ampere)
    MODEL=RedHatAI/Qwen3.5-35B-A3B-quantized.w8a8 TAG_PREFIX=q35-w8a8-tp2 TP=2 GPU_UTIL=0.85 \
        sbatch --export=ALL --gres=gpu:a100:2 --cpus-per-task=64 --mem=128G --job-name="q-w8a8" slurm/quants_qwen35.slurm
fi

echo "Suivi : squeue --me"
