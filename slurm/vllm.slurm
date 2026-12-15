#!/bin/bash
# Serve one model with vLLM on the allocated GPU(s), then run on it:
#   1. the RAG pipeline (batch 1): per-stage latency + quality
#   2. vllm bench serve: throughput / latency vs number of concurrent users
#
# Usage (variables choose the variant):
#   sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=vllm-moe-int4 slurm/vllm.slurm
#   sbatch --gres=gpu:a100:2 --cpus-per-task=64 --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-FP8,TP=2,TAG=vllm-moe-fp8-tp2 slurm/vllm.slurm
#SBATCH --job-name=rag_vllm
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # FT3 rule: 32 CPUs per GPU
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/vllm_%j.out
#SBATCH --error=logs/vllm_%j.err

MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B-GPTQ-Int4}
TP=${TP:-1}
TAG=${TAG:-vllm}
# Optional: memory share for vLLM and extra server flags, e.g. for the 27B:
#   GPU_UTIL=0.90 EXTRA_ARGS="--language-model-only" (text only, no vision encoder)
GPU_UTIL=${GPU_UTIL:-0.85}
EXTRA_ARGS=${EXTRA_ARGS:-}
# PIPELINE_ONLY=1: RAG pipeline only, no load test (e.g. to save the answers again)
PIPELINE_ONLY=${PIPELINE_ONLY:-0}
PORT=$((20000 + SLURM_JOB_ID % 10000))

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
# Compilation caches in $STORE: by default torch puts them in the job's TMPDIR
# (/scratch/<jobid>), which the next job cannot access, so the reused vLLM
# cache crashes. $STORE also avoids the small HOME quota.
export VLLM_CACHE_ROOT="$STORE/vllm_cache"
export TORCHINDUCTOR_CACHE_DIR="$STORE/torchinductor_cache"
export TRITON_CACHE_DIR="$STORE/triton_cache"
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/bench

echo "Node: $(hostname) | Job: $SLURM_JOB_ID | Model: $MODEL | TP: $TP | $(date)"
nvidia-smi

# The LLM server shares the GPU with the embedding model and the FAISS index:
# leave ~15% of the memory for them.
vllm serve "$MODEL" --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len 8192 $EXTRA_ARGS &
SERVER_PID=$!
# Stop the server whatever happens (end of script, client crash, scancel)
trap 'kill $SERVER_PID 2>/dev/null' EXIT

# Wait until the server answers (model loading can take a few minutes)
until curl -s "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "vLLM server died"; exit 1; fi
    sleep 10
done
echo "Server ready: $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

# 1. RAG pipeline, one request at a time
python -m rag.pipeline --backend api --llm "$MODEL" \
    --api-url "http://localhost:$PORT/v1" --top-k 3 --n-questions 200 --tag "$TAG"

# 2. Load test. Input/output lengths match the RAG prompts (~3 passages + question,
#    about 700 tokens, short answers); ignore-eos keeps the output length fixed.
# Do not run the load test against a dead server (it would save empty results)
if ! kill -0 $SERVER_PID 2>/dev/null; then echo "vLLM server died during the RAG run"; exit 1; fi

if [ "$PIPELINE_ONLY" = 1 ]; then exit 0; fi

BENCH="vllm bench serve --model $MODEL --port $PORT --dataset-name random
       --random-input-len 700 --random-output-len 64 --ignore-eos"

# Warm-up, not saved: the first loaded requests trigger lazy initialisations
$BENCH --num-prompts 64 --max-concurrency 16 --seed 999

# Each run uses its own seed: with the same seed every run sends the same
# random prompts, which vLLM's prefix cache has already seen (TTFT too low).

# 3 repetitions of each concurrency level, to check that results are stable
for REP in 1 2 3; do
    for C in 1 4 16 32 64; do
        $BENCH --num-prompts $((C * 8)) --max-concurrency "$C" --seed $((REP * 100 + C)) \
            --save-result --result-dir results/bench \
            --result-filename "${TAG}_c${C}_r${REP}.json"
    done
done
