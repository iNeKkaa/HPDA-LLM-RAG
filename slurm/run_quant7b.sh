#!/bin/bash
# Lot B5 : quantification du 7B dans vLLM (2 jobs A100, ~40 min chacun).
# Même modèle que la référence Qwen2.5-7B BF16 (tag vllm-7b-bf16), en INT8 (GPTQ) et en
# INT4 (AWQ). Hypothèse à vérifier : le décodage (TPOT) accélère, car il lit moins
# d'octets, mais pas le premier token (TTFT), car le prefill est limité par le calcul.
# Pipeline + test de charge complet.
# Résultats : results/pipeline_quant7b.jsonl, results/bench/vllm-7b-{int8,int4}_c*_r*.json
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
export OUT=results/pipeline_quant7b.jsonl
MODEL=Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8 TAG=vllm-7b-int8 sbatch --export=ALL slurm/vllm.slurm
MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ TAG=vllm-7b-int4 sbatch --export=ALL slurm/vllm.slurm
echo "Suivi : squeue -u \$USER   |   résumé une fois fini : python -m rag.summarize | grep 7b-int"
