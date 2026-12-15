#!/bin/bash
# Same experiment as vllm.slurm, with SGLang as the serving engine.
# The server runs in its own environment ($STORE/sglang_venv); the client side
# (RAG pipeline + load test) is exactly the same as for vLLM, so the engine
# comparison is fair.
#
# Usage:
#   sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=sglang-moe-int4 slurm/sglang.slurm
#SBATCH --job-name=rag_sglang
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # FT3 rule: 32 CPUs per GPU
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sglang_%j.out
#SBATCH --error=logs/sglang_%j.err

MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B-GPTQ-Int4}
TP=${TP:-1}
TAG=${TAG:-sglang}
# Extra server flags. GPTQ checkpoints store their scales in FP16 and the SGLang
# MoE kernel refuses BF16 activations with them: use EXTRA_ARGS="--dtype float16"
# and SGLANG_MAMBA_CONV_DTYPE=float16 (linear-attention conv state, BF16 by default).
EXTRA_ARGS=${EXTRA_ARGS:-}
PORT=$((20000 + SLURM_JOB_ID % 10000))

module purge
module load python/3.10.8
# SGLang compiles some kernels at start-up (JIT, C++20): it needs a recent nvcc,
# the default one on FT3 is CUDA 11.2.
module load cuda/12.8.0
export HF_HOME="$STORE/hf_cache"
# JIT kernel caches (flashinfer, triton...) out of the small HOME and the per-job TMPDIR
export XDG_CACHE_HOME="$STORE/xdg_cache"
export TRITON_CACHE_DIR="$STORE/triton_cache"
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/bench

echo "Node: $(hostname) | Job: $SLURM_JOB_ID | Model: $MODEL | TP: $TP | $(date)"
nvidia-smi

# Server, in the SGLang environment. mem-fraction-static plays the role of
# vLLM's gpu-memory-utilization: room is left for the embedding model + FAISS.
"$STORE/sglang_venv/bin/python" -m sglang.launch_server --model-path "$MODEL" \
    --port "$PORT" --tp "$TP" \
    --mem-fraction-static 0.80 \
    --context-length 8192 $EXTRA_ARGS &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

until curl -s "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "SGLang server died"; exit 1; fi
    sleep 10
done
echo "Server ready: $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

# Client side: same environment and same tools as the vLLM runs
source "$STORE/rag_venv/bin/activate"

# 1. RAG pipeline, one request at a time
python -m rag.pipeline --backend api --llm "$MODEL" \
    --api-url "http://localhost:$PORT/v1" --top-k 3 --n-questions 200 --tag "$TAG"

# 2. Load test with the same client as for vLLM (OpenAI-compatible completions)
# Do not run the load test against a dead server (it would save empty results)
if ! kill -0 $SERVER_PID 2>/dev/null; then echo "SGLang server died during the RAG run"; exit 1; fi

BENCH="vllm bench serve --backend openai --model $MODEL --port $PORT --dataset-name random
       --random-input-len 700 --random-output-len 64 --ignore-eos"

$BENCH --num-prompts 64 --max-concurrency 16 --seed 999   # warm-up, not saved

for REP in 1 2 3; do
    for C in 1 4 16 32 64; do
        $BENCH --num-prompts $((C * 8)) --max-concurrency "$C" --seed $((REP * 100 + C)) \
            --save-result --result-dir results/bench \
            --result-filename "${TAG}_c${C}_r${REP}.json"
    done
done
