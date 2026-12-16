#!/bin/bash
# Reranker : FAISS ramène N passages candidats, le cross-encoder bge-reranker-base garde
# les 3 meilleurs. On compare N = 0 (sans reranker), 10, 20 et 50 :
#   qualité (Recall@3, EM, F1) contre latence ajoutée avant le LLM (donc sur le TTFT).
# Un seul serveur vLLM (MoE INT4) pour les 4 variantes, pipeline seul (batch 1).
#
# Utilisation (ou slurm/run_rerank.sh) :
#   sbatch slurm/rerank.slurm
#SBATCH --job-name=rag_rerank
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/rerank_%j.out
#SBATCH --error=logs/rerank_%j.err

MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B-GPTQ-Int4}
OUT=results/pipeline_rerank.jsonl   # fichier propre à ce lot (pas de conflit Git)
PORT=$((20000 + SLURM_JOB_ID % 10000))

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
export VLLM_CACHE_ROOT="$STORE/vllm_cache"
export TORCHINDUCTOR_CACHE_DIR="$STORE/torchinductor_cache"
export TRITON_CACHE_DIR="$STORE/triton_cache"
cd "$SLURM_SUBMIT_DIR"
mkdir -p results

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | Modèle : $MODEL | $(date)"

vllm serve "$MODEL" --port "$PORT" --gpu-memory-utilization 0.85 --max-model-len 8192 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

until curl -s "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur vLLM est mort"; exit 1; fi
    sleep 10
done
echo "Serveur prêt : $(date)"

for N in 0 10 20 50; do
    python -m rag.pipeline --backend api --llm "$MODEL" \
        --api-url "http://localhost:$PORT/v1" --top-k 3 --n-questions 200 \
        --rerank-candidates "$N" --tag "vllm-moe-int4-rerank${N}" --out "$OUT"
done
