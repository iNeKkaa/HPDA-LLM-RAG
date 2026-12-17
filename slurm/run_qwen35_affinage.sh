#!/bin/bash
# Phase 2, Qwen3.5-35B-A3B (session B) : 2 derniers affinages autour de rr5-k1.
# Pipeline RAG seul (1 utilisateur, 195 questions mesurées), aucun téléchargement nécessaire.
# Résultats ajoutés dans : results/configs_qwen35.jsonl
set -e
cd "$(dirname "$0")/.."
mkdir -p logs

export MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4
export OUT=results/configs_qwen35.jsonl
export PIPELINE_ONLY=1

MTP3='--speculative-config {"method":"mtp","num_speculative_tokens":3}'

lancer() {
    TAG="vllm-moe-int4-$1" EXTRA_ARGS="$2" PIPE_ARGS="$3" \
        sbatch --export=ALL --time=00:25:00 --job-name="q35-$1" slurm/vllm.slurm
}

lancer rr5-k1-mtp3  "$MTP3" "--rerank-candidates 5 --top-k 1"
lancer large-rr5-k1 ""      "--embed BAAI/bge-large-en-v1.5 --rerank-candidates 5 --top-k 1"

echo "Suivi : squeue --me"
