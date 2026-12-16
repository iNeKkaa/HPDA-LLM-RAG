#!/bin/bash
# Phase 2, Qwen4 (session A) : série 1, un réglage à la fois par rapport à la référence.
# Pipeline RAG seul (1 utilisateur, 195 questions mesurées), aucun téléchargement nécessaire.
# Résultats : results/configs_qwen4.jsonl et results/answers/llamacpp-qwen4-*.jsonl
# Après coup : python -m rag.configs results/configs_qwen4.jsonl --ref llamacpp-qwen4-ref
set -e
cd "$(dirname "$0")/.."
mkdir -p logs

export GGUF=UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export HF_MODEL=Qwen/Qwen4-35B-A3B
export OUT=results/configs_qwen4.jsonl
export PIPELINE_ONLY=1
# Toujours : pas de copie des requêtes en RAM hôte, table Engram chargée en RAM (sinon lue
# sur disque à la demande : TTFT x3,7, voir le journal)
BASE="--cache-ram 0 --lazy-mode off"

lancer() {  # $1 = suffixe du tag, $2 = options du serveur en plus, $3 = options du pipeline
    TAG="llamacpp-qwen4-$1" EXTRA_ARGS="$BASE $2" PIPE_ARGS="$3" \
        sbatch --export=ALL --time=01:00:00 --job-name="q4-$1" slurm/llamacpp.slurm
}

lancer ref       ""                                                 ""   # référence remesurée dans la même série
lancer k1        ""                                                 "--top-k 1"
lancer k5        ""                                                 "--top-k 5"
lancer rr20-k1   ""                                                 "--rerank-candidates 20 --top-k 1"   # MiniLM
lancer mtp2      "--spec-type draft-mtp --spec-draft-n-max 2"        ""   # couche MTP déjà dans le GGUF
lancer ub1024    "--ubatch-size 1024"                               ""   # prompt (~560 tokens) en un seul lot (défaut 512) ; 2048 : 13 Go de tampons, ne tient pas
lancer fa-off    "--flash-attn off"                                 ""   # le défaut est « auto »
lancer kv8       "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0" ""
(export PARALLEL=1 CTX=4096; lancer np1 "" "")                      # une seule requête servie à la fois

echo "Suivi : squeue -u \$USER   |   journaux : logs/llamacpp_<job>.out"
