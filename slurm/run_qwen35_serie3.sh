#!/bin/bash
# Phase 2, Qwen3.5-35B-A3B (session B) : série 3, affinage des bords (rr5, k=2, MTP 1/5, language-model-only).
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
MTP5='--speculative-config {"method":"mtp","num_speculative_tokens":5}'

lancer() {  # $1 = suffixe du tag, $2 = options serveur, $3 = options pipeline
    TAG="vllm-moe-int4-$1" EXTRA_ARGS="$2" PIPE_ARGS="$3" \
        sbatch --export=ALL --time=00:25:00 --job-name="q35-$1" slurm/vllm.slurm
}

lancer rr5-k1         ""                    "--rerank-candidates 5 --top-k 1"
lancer k2             ""                    "--top-k 2"
lancer rr10-k1-mtp1   "$MTP1"               "--rerank-candidates 10 --top-k 1"
lancer rr10-k1-mtp5   "$MTP5"               "--rerank-candidates 10 --top-k 1"
lancer rr10-k1-lmonly "--language-model-only" "--rerank-candidates 10 --top-k 1"

lancer k2-mtp3        '--speculative-config {"method":"mtp","num_speculative_tokens":3}' "--top-k 2"

echo "Suivi : squeue -u \$USER   |   classement : python -m rag.configs results/configs_qwen35.jsonl --ref vllm-moe-int4-ref"
