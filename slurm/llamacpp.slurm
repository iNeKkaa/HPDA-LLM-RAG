#!/bin/bash
# Même expérience que vllm.slurm, avec llama.cpp (llama-server) comme moteur de service.
# Les modèles sont des fichiers GGUF dans $STORE/gguf ; le côté client (pipeline RAG
# + test de charge) est le même que pour vLLM et SGLang.
# Tourne aussi sur les GPU T4 (partition viz) pour la comparaison d'architectures GPU.
#
# Utilisation (A100) :
#   sbatch --export=ALL,GGUF=Qwen3.5-9B-Q4_K_M.gguf,HF_MODEL=Qwen/Qwen3.5-9B,TAG=llamacpp-9b-q4km-a100 slurm/llamacpp.slurm
# Qwen4 : la table Engram (per_layer_token_embd, 11,5 Go) est toujours côté CPU (couche
# d'entrée). Par défaut (--lazy-mode auto, tables > 4 Gio), llama.cpp ne la garde pas en
# mémoire : il en lit les lignes sur disque à la demande ($STORE, réseau). --lazy-mode off la
# charge entièrement en RAM. EXTRA_ARGS remplace la valeur par défaut : garder --cache-ram 0.
#   sbatch --time=02:00:00 --export=ALL,GGUF=UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf,HF_MODEL=Qwen/Qwen4-35B-A3B,TOKENIZER=<snapshot>/tokenizer-compat,EXTRA_ARGS="--cache-ram 0 --lazy-mode off",TAG=llamacpp-qwen4-q4km-engram-ram slurm/llamacpp.slurm
# Utilisation (T4, partition viz : 1 seul T4 par utilisateur) :
#   sbatch -p viz --gres=gpu:t4:1 --cpus-per-task=8 --mem=32G --export=ALL,GGUF=...,HF_MODEL=...,TAG=... slurm/llamacpp.slurm
#SBATCH --job-name=rag_llamacpp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/llamacpp_%j.out
#SBATCH --error=logs/llamacpp_%j.err

GGUF=${GGUF:-Qwen3.5-9B-Q4_K_M.gguf}
HF_MODEL=${HF_MODEL:-Qwen/Qwen3.5-9B}  # modèle d'origine : nom servi + tokenizer du test de charge
TAG=${TAG:-llamacpp}
# Tokenizer du test de charge (par défaut celui de HF_MODEL). Qwen4 range le sien dans un
# sous-dossier : TOKENIZER=<snapshot>/tokenizer-compat (même découpage que Qwen3.5).
TOKENIZER=${TOKENIZER:-$HF_MODEL}
# llama-server sert au plus PARALLEL requêtes à la fois. Elles partagent un KV cache
# de PARALLEL*1024 tokens (--kv-unified) : sans cela chaque requête est limitée à
# 1024 tokens et les prompts RAG les plus longs (~1300 tokens) sont refusés.
PARALLEL=${PARALLEL:-64}
# CTX : taille totale du KV cache en tokens. Avec PARALLEL=1, mettre CTX=4096 (une seule
# requête, mais il faut de la place pour les prompts les plus longs).
CTX=${CTX:-$((PARALLEL * 1024))}
# PIPELINE_ONLY=1 : pipeline RAG seul, sans test de charge
PIPELINE_ONLY=${PIPELINE_ONLY:-0}
# OUT : fichier de résultats du pipeline. PIPE_ARGS : options en plus pour rag.pipeline
# (phase 2, recherche des configs), p. ex. PIPE_ARGS="--top-k 1" ou
# PIPE_ARGS="--rerank-candidates 20 --top-k 1" ou PIPE_ARGS="--embed BAAI/bge-large-en-v1.5".
OUT=${OUT:-results/pipeline.jsonl}
PIPE_ARGS=${PIPE_ARGS:-}
# BENCH_INPUT : longueur des prompts du test de charge, en tokens. 700 ~ 3 passages + question ;
# pour une config qui n'envoie qu'un passage (reranker -> 1), mettre ~300.
BENCH_INPUT=${BENCH_INPUT:-700}
# --cache-ram 0 : pas de copie de chaque requête terminée en RAM hôte. Par défaut llama-server
# sauvegarde l'état de chaque requête (~220 Mio pour Qwen3.5) pour le réutiliser ; avec
# des prompts tous différents, cela n'ajoute que copies et évictions (TTFT de 1-2 s à 1 utilisateur).
EXTRA_ARGS=${EXTRA_ARGS:---cache-ram 0}
PORT=$((20000 + SLURM_JOB_ID % 10000))

module purge
module load python/3.10.8 gcc/12.3.0 cuda/12.8.0  # environnement d'exécution du build llama.cpp
export HF_HOME="$STORE/hf_cache"
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/bench

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | GGUF : $GGUF | $(date)"
nvidia-smi

# -ngl 99 : toutes les couches sur le GPU. --jinja : chat template du modèle (nécessaire
# pour l'enable_thinking=False envoyé par le client).
"$STORE/llama.cpp/build/bin/llama-server" -m "$STORE/gguf/$GGUF" --alias "$HF_MODEL" \
    --port "$PORT" -ngl 99 -np "$PARALLEL" -c "$CTX" --kv-unified --jinja $EXTRA_ARGS &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

# -f : llama-server répond 503 pendant le chargement du modèle
until curl -sf "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur llama.cpp est mort"; exit 1; fi
    sleep 10
done
echo "Serveur prêt : $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

source "$STORE/rag_venv/bin/activate"

# 1. Pipeline RAG, une requête à la fois
python -m rag.pipeline --backend api --llm "$HF_MODEL" \
    --api-url "http://localhost:$PORT/v1" --top-k 3 --n-questions 200 --tag "$TAG" --out "$OUT" $PIPE_ARGS

# 2. Test de charge, mêmes client et graines que pour vLLM et SGLang
if [ "$PIPELINE_ONLY" = 1 ]; then exit 0; fi
if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur llama.cpp est mort pendant l'exécution RAG"; exit 1; fi

BENCH="vllm bench serve --backend openai --model $HF_MODEL --tokenizer $TOKENIZER --port $PORT --dataset-name random
       --random-input-len $BENCH_INPUT --random-output-len 64 --ignore-eos"

$BENCH --num-prompts 64 --max-concurrency 16 --seed 999   # échauffement, non sauvegardé

for REP in 1 2 3; do
    for C in 1 4 16 32 64; do
        $BENCH --num-prompts $((C * 8)) --max-concurrency "$C" --seed $((REP * 100 + C)) \
            --save-result --result-dir results/bench \
            --result-filename "${TAG}_c${C}_r${REP}.json"
    done
done
