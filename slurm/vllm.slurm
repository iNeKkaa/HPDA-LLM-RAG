#!/bin/bash
# Sert un modèle avec vLLM sur le(s) GPU alloué(s), puis lance dessus :
#   1. le pipeline RAG (batch 1) : latence par étape + qualité
#   2. vllm bench serve : débit / latence selon le nombre d'utilisateurs simultanés
#
# Utilisation (les variables choisissent la variante) :
#   sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=vllm-moe-int4 slurm/vllm.slurm
#   sbatch --gres=gpu:a100:2 --cpus-per-task=64 --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-FP8,TP=2,TAG=vllm-moe-fp8-tp2 slurm/vllm.slurm
#SBATCH --job-name=rag_vllm
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/vllm_%j.out
#SBATCH --error=logs/vllm_%j.err

MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B-GPTQ-Int4}
TP=${TP:-1}
TAG=${TAG:-vllm}
# Optionnel : part de mémoire pour vLLM et options serveur supplémentaires, p. ex. pour le 27B :
#   GPU_UTIL=0.90 EXTRA_ARGS="--language-model-only" (texte seul, sans encodeur de vision)
GPU_UTIL=${GPU_UTIL:-0.85}
EXTRA_ARGS=${EXTRA_ARGS:-}
# PIPELINE_ONLY=1 : pipeline RAG seul, sans test de charge (p. ex. pour ressauvegarder les réponses)
PIPELINE_ONLY=${PIPELINE_ONLY:-0}
# Fichier de résultats du pipeline : un fichier par lot (évite les conflits Git entre lots lancés en parallèle)
OUT=${OUT:-results/pipeline.jsonl}
# PIPE_ARGS : options en plus pour rag.pipeline (phase 2, recherche des configs), placées en
# dernier donc prioritaires, p. ex. PIPE_ARGS="--top-k 1" ou PIPE_ARGS="--rerank-candidates 20 --top-k 1"
PIPE_ARGS=${PIPE_ARGS:-}
# Modèle d'embedding du pipeline (lot B4 : bge-base, bge-large)
EMBED=${EMBED:-BAAI/bge-small-en-v1.5}
BENCH_INPUT=${BENCH_INPUT:-700}
PORT=$((20000 + SLURM_JOB_ID % 10000))

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
# Caches de compilation dans $STORE : par défaut torch les met dans le TMPDIR du job
# (/scratch/<jobid>), inaccessible au job suivant, donc le cache vLLM réutilisé
# plante. $STORE évite aussi le petit quota du HOME.
export VLLM_CACHE_ROOT="$STORE/vllm_cache"
export TORCHINDUCTOR_CACHE_DIR="$STORE/torchinductor_cache"
export TRITON_CACHE_DIR="$STORE/triton_cache"
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/bench

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | Modèle : $MODEL | TP : $TP | $(date)"
nvidia-smi

# Le serveur LLM partage le GPU avec le modèle d'embedding et l'index FAISS :
# leur laisser ~15 % de la mémoire.
vllm serve "$MODEL" --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len 8192 $EXTRA_ARGS &
SERVER_PID=$!
# Arrêter le serveur quoi qu'il arrive (fin du script, plantage du client, scancel)
trap 'kill $SERVER_PID 2>/dev/null' EXIT

# Attendre que le serveur réponde (le chargement du modèle peut prendre quelques minutes)
until curl -s "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur vLLM est mort"; exit 1; fi
    sleep 10
done
echo "Serveur prêt : $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

# 1. Pipeline RAG, une requête à la fois
python -m rag.pipeline --backend api --llm "$MODEL" \
    --api-url "http://localhost:$PORT/v1" --top-k 3 --n-questions 200 --embed "$EMBED" --tag "$TAG" --out "$OUT" $PIPE_ARGS

# 2. Test de charge. Les longueurs d'entrée/sortie correspondent aux prompts RAG (~3 passages
#    + question, environ 700 tokens, réponses courtes) ; ignore-eos fixe la longueur de sortie.
# Ne pas lancer le test de charge sur un serveur mort (il sauvegarderait des résultats vides)
if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur vLLM est mort pendant l'exécution RAG"; exit 1; fi

if [ "$PIPELINE_ONLY" = 1 ]; then exit 0; fi

BENCH="vllm bench serve --model $MODEL --port $PORT --dataset-name random
       --random-input-len $BENCH_INPUT --random-output-len 64 --ignore-eos"

# Échauffement, non sauvegardé : les premières requêtes sous charge déclenchent des initialisations paresseuses
$BENCH --num-prompts 64 --max-concurrency 16 --seed 999

# Chaque exécution a sa propre graine : avec la même graine, chaque exécution envoie les
# mêmes prompts aléatoires, déjà vus par le prefix cache de vLLM (TTFT trop bas).

# 3 répétitions de chaque niveau de concurrence, pour vérifier la stabilité des résultats
for REP in 1 2 3; do
    for C in 1 4 16 32 64; do
        $BENCH --num-prompts $((C * 8)) --max-concurrency "$C" --seed $((REP * 100 + C)) \
            --save-result --result-dir results/bench \
            --result-filename "${TAG}_c${C}_r${REP}.json"
    done
done
