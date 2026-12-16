#!/bin/bash
# Phase 2, étape 4, Qwen3.5-35B-A3B (session B) : test de charge (1 -> 64 utilisateurs)
# des 3 configs retenues + profilage PyTorch de MTP-3 (vllm-moe-int4 déjà profilé).
#   cfg-ttft : k=2 (pro-TTFT / mid, prompt ~390 tokens -> BENCH_INPUT=400)
#   cfg-tpot : reranker MiniLM 10 -> 1 + MTP-3 (pro-TPOT, prompt ~220 tokens -> BENCH_INPUT=250)
#   cfg-mid  : reranker MiniLM 5 -> 1 (équilibré haute qualité F1 80,4, BENCH_INPUT=250)
# Résultats : results/configs_qwen35.jsonl et results/bench/vllm-moe-int4-cfg-*_c*_r*.json
set -e
cd "$(dirname "$0")/.."
mkdir -p logs

export MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4
export OUT=results/configs_qwen35.jsonl
export PIPELINE_ONLY=0

MTP3='--speculative-config {"method":"mtp","num_speculative_tokens":3}'

lancer4() {  # $1 = suffixe, $2 = EXTRA_ARGS, $3 = PIPE_ARGS, $4 = BENCH_INPUT
    TAG="vllm-moe-int4-$1" EXTRA_ARGS="$2" PIPE_ARGS="$3" BENCH_INPUT="$4" \
        sbatch --export=ALL --time=01:00:00 --job-name="q35-$1" slurm/vllm.slurm
}

lancer4 cfg-ttft ""      "--top-k 2"                       400
lancer4 cfg-tpot "$MTP3" "--rerank-candidates 10 --top-k 1" 250
lancer4 cfg-mid  ""      "--rerank-candidates 5 --top-k 1"  250

# Profilage PyTorch du serveur MTP-3 (vllm-moe-int4 de référence est déjà dans results/profiling/)
TAG=vllm-moe-int4-mtp3 EXTRA_ARGS="$MTP3" sbatch --export=ALL slurm/profile_vllm.slurm

echo "Suivi : squeue --me   |   résumé : python -m rag.summarize | grep cfg-"
