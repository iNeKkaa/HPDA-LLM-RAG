#!/bin/bash
# Phase 3 Qwen3.5 : quantification maison (RTN sans calibration + GPTQ calibré SQuAD train)
# puis évaluation dans vLLM 0.19.1 contre le preset officiel Qwen/Qwen3.5-35B-A3B-GPTQ-Int4.
# Après coup : python -m rag.configs results/quant_qwen35.jsonl --ref q35-maison-preset-ref
set -e
cd "$(dirname "$0")/.."
mkdir -p logs "$STORE/qwen35_maison"

J_RTN=$(sbatch --parsable --job-name=q35-rtn --time=01:00:00 \
    --export=ALL,MODE=rtn,OUTDIR="$STORE/qwen35_maison/rtn-nocal" \
    slurm/quantize_qwen35.slurm)

J_GPTQ=$(sbatch --parsable --job-name=q35-gptq --time=04:00:00 \
    --export=ALL,MODE=gptq,OUTDIR="$STORE/qwen35_maison/gptq-squad",NUM_SAMPLES=256 \
    slurm/quantize_qwen35.slurm)

J_EV_PRE=$(sbatch --parsable --job-name=ev-preset \
    --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG_PREFIX=q35-maison-preset \
    slurm/eval_quant_qwen35.slurm)

J_EV_RTN=$(sbatch --parsable --job-name=ev-rtn --dependency=afterok:$J_RTN \
    --export=ALL,MODEL="$STORE/qwen35_maison/rtn-nocal",TAG_PREFIX=q35-maison-rtn-nocal \
    slurm/eval_quant_qwen35.slurm)

J_EV_GPTQ=$(sbatch --parsable --job-name=ev-gptq --dependency=afterok:$J_GPTQ \
    --export=ALL,MODEL="$STORE/qwen35_maison/gptq-squad",TAG_PREFIX=q35-maison-gptq-squad \
    slurm/eval_quant_qwen35.slurm)

echo "Jobs soumis :"
echo "  q35-rtn   : $J_RTN  -> ev-rtn    : $J_EV_RTN"
echo "  q35-gptq  : $J_GPTQ -> ev-gptq   : $J_EV_GPTQ"
echo "  ev-preset : $J_EV_PRE"
