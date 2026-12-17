#!/bin/bash
# Compare les formats de poids de Qwen3.5-35B-A3B sur les 3 configs finales (k2, rr5-k1, large-rr5-k1).
# Un seul serveur vLLM par format, puis les 3 configs RAG passent dessus (batch 1, 195 questions).
# Résultats : results/quants_qwen35.jsonl et results/answers/<TAG_PREFIX>-*.jsonl
#SBATCH --job-name=q35_quant
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/quant_%j.out
#SBATCH --error=logs/quant_%j.err

MODEL=${MODEL:?MODEL requis}
TAG_PREFIX=${TAG_PREFIX:?TAG_PREFIX requis}
TP=${TP:-1}
GPU_UTIL=${GPU_UTIL:-0.85}
MAX_LEN=${MAX_LEN:-8192}
EXTRA_ARGS=${EXTRA_ARGS:-}
OUT=${OUT:-results/quants_qwen35.jsonl}
PORT=$((20000 + SLURM_JOB_ID % 10000))

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
export VLLM_CACHE_ROOT="$STORE/vllm_cache"
export TORCHINDUCTOR_CACHE_DIR="$STORE/torchinductor_cache"
export TRITON_CACHE_DIR="$STORE/triton_cache"
cd "$SLURM_SUBMIT_DIR"
mkdir -p results logs

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | Format : $TAG_PREFIX | Modèle : $MODEL | TP : $TP | $(date)"
nvidia-smi

vllm serve "$MODEL" --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAX_LEN" $EXTRA_ARGS &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

until curl -s "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur vLLM est mort"; exit 1; fi
    sleep 10
done
echo "Serveur prêt : $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

URL="http://localhost:$PORT/v1"
python -m rag.pipeline --backend api --llm "$MODEL" --api-url "$URL" \
    --top-k 2 --n-questions 200 --tag "${TAG_PREFIX}-k2" --out "$OUT"

python -m rag.pipeline --backend api --llm "$MODEL" --api-url "$URL" \
    --top-k 1 --rerank-candidates 5 --n-questions 200 --tag "${TAG_PREFIX}-rr5-k1" --out "$OUT"

python -m rag.pipeline --backend api --llm "$MODEL" --api-url "$URL" \
    --embed BAAI/bge-large-en-v1.5 --top-k 1 --rerank-candidates 5 --n-questions 200 \
    --tag "${TAG_PREFIX}-large-rr5-k1" --out "$OUT"
