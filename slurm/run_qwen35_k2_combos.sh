#!/bin/bash
# Phase 2, Qwen3.5-35B-A3B (session B) : combinaisons manquantes autour de k=2.
# Pipeline RAG seul (1 utilisateur, 195 questions mesurées), aucun téléchargement nécessaire.
# Résultats ajoutés dans : results/configs_qwen35.jsonl
# Après coup : python -m rag.configs results/configs_qwen35.jsonl --ref vllm-moe-int4-ref
set -e
cd "$(dirname "$0")/.."
mkdir -p logs

export MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4
export OUT=results/configs_qwen35.jsonl
export PIPELINE_ONLY=1

MTP1='--speculative-config {"method":"mtp","num_speculative_tokens":1}'

lancer() {  # $1 = suffixe du tag, $2 = options serveur, $3 = options pipeline
    TAG="vllm-moe-int4-$1" EXTRA_ARGS="$2" PIPE_ARGS="$3" \
        sbatch --export=ALL --time=00:25:00 --job-name="q35-$1" slurm/vllm.slurm
}

lancer large-k2  ""      "--embed BAAI/bge-large-en-v1.5 --top-k 2"
lancer rr5-k2    ""      "--rerank-candidates 5 --top-k 2"
lancer rr10-k2   ""      "--rerank-candidates 10 --top-k 2"
lancer k2-mtp1   "$MTP1" "--top-k 2"

echo "Suivi : squeue --me   |   classement : python -m rag.configs results/configs_qwen35.jsonl --ref vllm-moe-int4-ref"
