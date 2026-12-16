#!/bin/bash
# Phase 2, Qwen4 (session A). Pipeline RAG seul (1 utilisateur, 195 questions mesurées),
# aucun téléchargement nécessaire.
#   ./slurm/run_qwen4_configs.sh 1   série 1 : un réglage à la fois par rapport à la référence
#   ./slurm/run_qwen4_configs.sh 2   série 2 : combinaisons des réglages gagnants de la série 1
#   ./slurm/run_qwen4_configs.sh 3   série 3 : lot de prefill 1024 combiné au reranker
#   ./slurm/run_qwen4_configs.sh 4   les 3 configs retenues, avec test de charge (1 -> 64 utilisateurs)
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

RR1="--rerank-candidates 20 --top-k 1"                  # reranker MiniLM, 1 seul passage envoyé
MTP="--spec-type draft-mtp --spec-draft-n-max"           # + nombre de tokens proposés d'avance

if [ "${1:-1}" = 1 ]; then
    lancer ref       ""                                                 ""   # référence remesurée dans la même série
    lancer k1        ""                                                 "--top-k 1"
    lancer k5        ""                                                 "--top-k 5"
    lancer rr20-k1   ""                                                 "--rerank-candidates 20 --top-k 1"   # MiniLM
    lancer mtp2      "--spec-type draft-mtp --spec-draft-n-max 2"        ""   # couche MTP déjà dans le GGUF
    lancer ub1024    "--ubatch-size 1024"                               ""   # prompt (~560 tokens) en un seul lot (défaut 512) ; 2048 : 13 Go de tampons, ne tient pas
    lancer fa-off    "--flash-attn off"                                 ""   # le défaut est « auto »
    lancer kv8       "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0" ""
    (export PARALLEL=1 CTX=4096; lancer np1 "" "")                      # une seule requête servie à la fois
elif [ "$1" = 4 ]; then
    # Configs retenues (journal, 16/12). Pipeline (nouvelle mesure, aussi utile pour le bruit)
    # puis test de charge. Prompts du test de charge : 300 tokens quand le reranker n'envoie
    # qu'un passage, 700 sinon. Limite : les prompts du test sont aléatoires, le MTP y devine
    # moins bien que sur de vraies réponses RAG (vu sur Qwen3.5, lot B2) : son gain sous
    # charge est sous-estimé.
    export PIPELINE_ONLY=0
    export TOKENIZER=$(ls -d "$STORE"/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat | head -1)
    lancer4() { TAG="llamacpp-qwen4-$1" EXTRA_ARGS="$BASE $2" PIPE_ARGS="$3" BENCH_INPUT="$4" \
                    sbatch --export=ALL --time=02:30:00 --job-name="q4-$1" slurm/llamacpp.slurm; }
    lancer4 cfg-ttft "--ubatch-size 1024" "$RR1" 300   # pro-TTFT
    lancer4 cfg-tpot "$MTP 3"             ""     700   # pro-TPOT
    lancer4 cfg-mid  "$MTP 2"             "$RR1" 300   # mid
elif [ "$1" = 3 ]; then
    # ub1024 seul : TTFT perçu -44 ms (prompt de ~560 tokens en un lot au lieu de deux).
    # Avec 1 seul passage (~250 tokens), le prompt tient déjà dans le lot par défaut de 512 :
    # vérifier s'il reste un gain une fois combiné au reranker.
    lancer rr20-k1-ub1024    "--ubatch-size 1024"          "$RR1"
    (export PARALLEL=1 CTX=4096; lancer rr20-k1-mtp2-np1-ub1024 "$MTP 2 --ubatch-size 1024" "$RR1")
else
    # Série 1 (16/12) : reranker -> 1 passage = TTFT -92 ms et F1 +1,3 ; MTP = TPOT -25 % ;
    # 1 requête à la fois = TTFT -30 ms ; KV 8 bits et k = 5 n'apportent rien.
    (export PARALLEL=1 CTX=4096; lancer rr20-k1-np1      ""          "$RR1")   # candidat pro-TTFT
    (export PARALLEL=1 CTX=4096; lancer mtp2-np1         "$MTP 2"    "")       # candidat pro-TPOT
    lancer mtp3              "$MTP 3"    ""                                     # 3 tokens d'avance au lieu de 2
    lancer rr20-k1-mtp2      "$MTP 2"    "$RR1"                                 # candidat mid
    (export PARALLEL=1 CTX=4096; lancer rr20-k1-mtp2-np1 "$MTP 2"    "$RR1")   # tout combiné
fi

echo "Suivi : squeue -u \$USER   |   journaux : logs/llamacpp_<job>.out"
