#!/bin/bash
# Profilage d'un modèle servi par vLLM : temps GPU par famille de noyaux, pour le prefill
# et pour le décodage d'une vraie requête RAG (1 utilisateur).
# Sert à expliquer les mesures, p. ex. pourquoi le prefill du MoE est 2× plus lent que
# celui d'un 7B dense.
# --enforce-eager : sans CUDA graphs, sinon le profileur ne voit pas les noyaux un par un
# (les durées absolues sont donc un peu plus longues qu'en service normal).
# --no-enable-prefix-caching : l'échauffement envoie les mêmes questions que les requêtes
# profilées ; avec le cache de préfixe, une partie du prefill serait sautée (biais vu sur
# le 7B : 52 % de hits).
#
# Utilisation :
#   sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=vllm-moe-int4 slurm/profile_vllm.slurm
#   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-7B-Instruct,TAG=vllm-7b-bf16 slurm/profile_vllm.slurm
#SBATCH --job-name=rag_profile
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/profile_%j.out
#SBATCH --error=logs/profile_%j.err

MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B-GPTQ-Int4}
TAG=${TAG:-vllm-moe-int4}
EXTRA_ARGS=${EXTRA_ARGS:-}
PORT=$((20000 + SLURM_JOB_ID % 10000))
# Traces brutes (volumineuses) dans $STORE ; seuls les résumés vont dans le dépôt
TRACES="$STORE/profiles/$TAG"

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
export VLLM_CACHE_ROOT="$STORE/vllm_cache"
export TORCHINDUCTOR_CACHE_DIR="$STORE/torchinductor_cache"
export TRITON_CACHE_DIR="$STORE/triton_cache"
cd "$SLURM_SUBMIT_DIR"
rm -rf "$TRACES"; mkdir -p "$TRACES/run"

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | Modèle : $MODEL | $(date)"

vllm serve "$MODEL" --port "$PORT" --gpu-memory-utilization 0.85 --max-model-len 8192 \
    --enforce-eager --no-enable-prefix-caching $EXTRA_ARGS \
    --profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$TRACES/run\", \"torch_profiler_with_stack\": false}" &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

until curl -s "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur vLLM est mort"; exit 1; fi
    sleep 10
done
echo "Serveur prêt : $(date)"

URL="http://localhost:$PORT/v1"
# Échauffement, non profilé
python -m rag.profile_requests --api-url "$URL" --model "$MODEL" --phase decode --repeat 3

for PHASE in prefill decode; do
    curl -s -X POST "localhost:$PORT/start_profile" > /dev/null
    python -m rag.profile_requests --api-url "$URL" --model "$MODEL" --phase "$PHASE" --repeat 5
    curl -s -X POST "localhost:$PORT/stop_profile" > /dev/null
    sleep 20   # le temps d'écrire la trace
    mv "$TRACES/run" "$TRACES/$PHASE"; mkdir -p "$TRACES/run"
    python -m rag.kernels "$TRACES/$PHASE" --tag "$TAG" --phase "$PHASE"
done
