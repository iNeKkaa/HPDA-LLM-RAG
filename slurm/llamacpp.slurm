#!/bin/bash
# Same experiment as vllm.slurm, with llama.cpp (llama-server) as the serving engine.
# Models are GGUF files in $STORE/gguf; the client side (RAG pipeline + load test)
# is the same as for vLLM and SGLang.
# Also runs on the T4 GPUs (partition viz) for the GPU architecture comparison.
#
# Usage (A100):
#   sbatch --export=ALL,GGUF=Qwen3.5-9B-Q4_K_M.gguf,HF_MODEL=Qwen/Qwen3.5-9B,TAG=llamacpp-9b-q4km-a100 slurm/llamacpp.slurm
# Usage (T4, 1 or 2 GPUs; the layers are split over the GPUs):
#   sbatch -p viz --gres=gpu:t4:1 --cpus-per-task=8 --mem=32G --export=ALL,GGUF=...,HF_MODEL=...,TAG=... slurm/llamacpp.slurm
#SBATCH --job-name=rag_llamacpp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # FT3 rule: 32 CPUs per GPU
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/llamacpp_%j.out
#SBATCH --error=logs/llamacpp_%j.err

GGUF=${GGUF:-Qwen3.5-9B-Q4_K_M.gguf}
HF_MODEL=${HF_MODEL:-Qwen/Qwen3.5-9B}  # original model: name served + tokenizer of the load test
TAG=${TAG:-llamacpp}
# llama-server serves at most PARALLEL requests at once. They share one KV cache
# of PARALLEL*1024 tokens (--kv-unified): without it each request is capped at
# 1024 tokens and the longest RAG prompts (~1300 tokens) are refused.
PARALLEL=${PARALLEL:-64}
# PIPELINE_ONLY=1: RAG pipeline only, no load test
PIPELINE_ONLY=${PIPELINE_ONLY:-0}
# --cache-ram 0: no copy of each finished request in host RAM. By default llama-server
# saves the state of every request (~220 MiB for Qwen3.5) to reuse it later; with
# all-different prompts it only adds copies and evictions (TTFT of 1-2 s at 1 user).
EXTRA_ARGS=${EXTRA_ARGS:---cache-ram 0}
PORT=$((20000 + SLURM_JOB_ID % 10000))

module purge
module load python/3.10.8 gcc/12.3.0 cuda/12.8.0  # runtime of the llama.cpp build
export HF_HOME="$STORE/hf_cache"
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/bench

echo "Node: $(hostname) | Job: $SLURM_JOB_ID | GGUF: $GGUF | $(date)"
nvidia-smi

# -ngl 99: every layer on the GPU. --jinja: model chat template (needed for
# enable_thinking=False sent by the client).
"$STORE/llama.cpp/build/bin/llama-server" -m "$STORE/gguf/$GGUF" --alias "$HF_MODEL" \
    --port "$PORT" -ngl 99 -np "$PARALLEL" -c $((PARALLEL * 1024)) --kv-unified --jinja $EXTRA_ARGS &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

# -f: llama-server answers 503 while the model is loading
until curl -sf "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "llama.cpp server died"; exit 1; fi
    sleep 10
done
echo "Server ready: $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

source "$STORE/rag_venv/bin/activate"

# 1. RAG pipeline, one request at a time
python -m rag.pipeline --backend api --llm "$HF_MODEL" \
    --api-url "http://localhost:$PORT/v1" --top-k 3 --n-questions 200 --tag "$TAG"

# 2. Load test, same client and seeds as for vLLM and SGLang
if [ "$PIPELINE_ONLY" = 1 ]; then exit 0; fi
if ! kill -0 $SERVER_PID 2>/dev/null; then echo "llama.cpp server died during the RAG run"; exit 1; fi

BENCH="vllm bench serve --backend openai --model $HF_MODEL --port $PORT --dataset-name random
       --random-input-len 700 --random-output-len 64 --ignore-eos"

$BENCH --num-prompts 64 --max-concurrency 16 --seed 999   # warm-up, not saved

for REP in 1 2 3; do
    for C in 1 4 16 32 64; do
        $BENCH --num-prompts $((C * 8)) --max-concurrency "$C" --seed $((REP * 100 + C)) \
            --save-result --result-dir results/bench \
            --result-filename "${TAG}_c${C}_r${REP}.json"
    done
done
