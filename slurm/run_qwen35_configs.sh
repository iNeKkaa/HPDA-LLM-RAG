#!/bin/bash
# Phase 2, Qwen3.5-35B-A3B (session B) : série 1, un réglage à la fois par rapport à la référence.
# Pipeline RAG seul (1 utilisateur, 195 questions mesurées), aucun téléchargement nécessaire.
# Résultats : results/configs_qwen35.jsonl et results/answers/vllm-moe-int4-*.jsonl
# Après coup : python -m rag.configs results/configs_qwen35.jsonl --ref vllm-moe-int4-ref
set -e
cd "$(dirname "$0")/.."
mkdir -p logs

export MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4
export OUT=results/configs_qwen35.jsonl
export PIPELINE_ONLY=1

lancer() {  # $1 = suffixe du tag, $2 = options du serveur en plus, $3 = options du pipeline
    TAG="vllm-moe-int4-$1" EXTRA_ARGS="$2" PIPE_ARGS="$3" \
        sbatch --export=ALL --time=00:25:00 --job-name="q35-$1" slurm/vllm.slurm
}

lancer ref         ""                                                             ""                                      # référence remesurée dans la même série
lancer k1          ""                                                             "--top-k 1"                             # moins de passages (prompt plus court)
lancer rr20-k1     ""                                                             "--rerank-candidates 20 --top-k 1"      # MiniLM : 20 candidats -> 1 passage
lancer large       ""                                                             "--embed BAAI/bge-large-en-v1.5"        # embedding plus précis (+4 pts F1)
lancer mtp3        '--speculative-config {"method":"mtp","num_speculative_tokens":3}' ""                                 # speculative decoding (3 tokens)
lancer batched2048 "--max-num-batched-tokens 2048"                                ""                                      # chunked prefill : morceaux de 2048 tokens
lancer batched8192 "--max-num-batched-tokens 8192"                                ""                                      # prefill complet sans découpage
lancer eager       "--enforce-eager"                                              ""                                      # sans CUDA graphs (impact TPOT/TTFT)
(export GPU_UTIL=0.70; lancer util70 "" "")                                                                               # laisse plus de VRAM libre à l'embedding

echo "Suivi : squeue -u \$USER   |   journaux : logs/vllm_<job>.out"
