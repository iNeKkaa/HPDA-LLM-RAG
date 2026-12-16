#!/bin/bash
# Compromis propre au RAG : nombre de passages donnés au LLM (top-k = 1, 3, 5, 10),
# avec et sans cache de préfixe de vLLM.
#   - plus de passages : plus de chances d'avoir la réponse (Recall@k, F1),
#     mais un prompt plus long, donc un prefill (TTFT) plus lent ;
#   - cache de préfixe : vLLM réutilise le début de prompt déjà calculé (consigne
#     système, et passages identiques entre questions sur le même paragraphe).
# Un seul serveur par job, les 4 valeurs de k passent dessus (pipeline seul, batch 1).
#
# Utilisation (les deux jobs, ou slurm/run_topk_prefix.sh qui les soumet) :
#   sbatch --export=ALL,PREFIX_CACHE=1 slurm/topk_prefix.slurm
#   sbatch --export=ALL,PREFIX_CACHE=0 slurm/topk_prefix.slurm
# Sur le MoE (Qwen3.5, attention linéaire), vLLM désactive le cache de préfixe quoi qu'on
# demande : pour le mesurer, un modèle à attention classique, avec un TAG à son nom :
#   sbatch --export=ALL,PREFIX_CACHE=1,MODEL=Qwen/Qwen2.5-7B-Instruct,TAG=vllm-7b-bf16 slurm/topk_prefix.slurm
#SBATCH --job-name=rag_topk
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/topk_%j.out
#SBATCH --error=logs/topk_%j.err

MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B-GPTQ-Int4}
PREFIX_CACHE=${PREFIX_CACHE:-1}
TAG=${TAG:-vllm-moe-int4}
# Fichier de résultats séparé de results/pipeline.jsonl : pas de conflit Git entre
# les personnes qui lancent des expériences en parallèle.
OUT=results/pipeline_topk_prefix.jsonl
PORT=$((20000 + SLURM_JOB_ID % 10000))

if [ "$PREFIX_CACHE" = 1 ]; then CACHE_FLAG=""; NAME=on; else CACHE_FLAG="--no-enable-prefix-caching"; NAME=off; fi

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
# Caches de compilation hors du HOME (quota) et du dossier temporaire du job
export VLLM_CACHE_ROOT="$STORE/vllm_cache"
export TORCHINDUCTOR_CACHE_DIR="$STORE/torchinductor_cache"
export TRITON_CACHE_DIR="$STORE/triton_cache"
# Active la route /reset_prefix_cache (vider le cache entre deux valeurs de k)
export VLLM_SERVER_DEV_MODE=1
cd "$SLURM_SUBMIT_DIR"
mkdir -p results

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | Modèle : $MODEL | cache de préfixe : $NAME | $(date)"

vllm serve "$MODEL" --port "$PORT" --gpu-memory-utilization 0.85 --max-model-len 8192 $CACHE_FLAG &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

until curl -s "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur vLLM est mort"; exit 1; fi
    sleep 10
done
echo "Serveur prêt : $(date)"

for K in 1 3 5 10; do
    # Sans ça, le run k=3 trouverait en cache les débuts de prompt du run k=1
    curl -s -X POST "localhost:$PORT/reset_prefix_cache" > /dev/null || echo "ATTENTION : cache non vidé"
    python -m rag.pipeline --backend api --llm "$MODEL" \
        --api-url "http://localhost:$PORT/v1" --top-k "$K" --n-questions 200 \
        --tag "${TAG}-k${K}-prefix-${NAME}" --out "$OUT"
done
