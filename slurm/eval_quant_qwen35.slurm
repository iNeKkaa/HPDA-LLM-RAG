#!/bin/bash
# Évalue une quantification INT4 de Qwen3.5-35B-A3B dans vLLM 0.19.1 sur 1×A100
# sur la référence (k=3) et nos 3 configs finales (k2, rr5-k1, large-rr5-k1).
# Résultats : results/quant_qwen35.jsonl et results/answers/<TAG_PREFIX>-*.jsonl
#SBATCH --job-name=q35_evalq
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_quant_q35_%j.out
#SBATCH --error=logs/eval_quant_q35_%j.err

MODEL=${MODEL:?MODEL requis}
TAG_PREFIX=${TAG_PREFIX:?TAG_PREFIX requis}
GPU_UTIL=${GPU_UTIL:-0.85}
MAX_LEN=${MAX_LEN:-8192}
EXTRA_ARGS=${EXTRA_ARGS:-}
OUT=${OUT:-results/quant_qwen35.jsonl}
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

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | Tag : $TAG_PREFIX | Modèle : $MODEL | $(date)"
nvidia-smi

vllm serve "$MODEL" --port "$PORT" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAX_LEN" \
    --language-model-only $EXTRA_ARGS &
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
    --top-k 3 --n-questions 200 --tag "${TAG_PREFIX}-ref" --out "$OUT"

python -m rag.pipeline --backend api --llm "$MODEL" --api-url "$URL" \
    --top-k 2 --n-questions 200 --tag "${TAG_PREFIX}-k2" --out "$OUT"

python -m rag.pipeline --backend api --llm "$MODEL" --api-url "$URL" \
    --top-k 1 --rerank-candidates 5 --n-questions 200 --tag "${TAG_PREFIX}-rr5-k1" --out "$OUT"

python -m rag.pipeline --backend api --llm "$MODEL" --api-url "$URL" \
    --embed BAAI/bge-large-en-v1.5 --top-k 1 --rerank-candidates 5 --n-questions 200 \
    --tag "${TAG_PREFIX}-large-rr5-k1" --out "$OUT"
