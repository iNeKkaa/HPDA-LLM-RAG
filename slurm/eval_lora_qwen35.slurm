#!/bin/bash
# Évalue Qwen3.5-35B-A3B fine-tuné LoRA (fusionné dans gptq-squad, puis LoRA dynamique --enable-lora)
# dans vLLM 0.19.1 sur 1×A100. Résultats : results/finetune_qwen35.jsonl.
#SBATCH --job-name=q35-ev-lora
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_lora_q35_%j.out
#SBATCH --error=logs/eval_lora_q35_%j.err

set -uo pipefail
N=${N:-4000}
OUT=${OUT:-results/finetune_qwen35.jsonl}
PORT1=$((21000 + SLURM_JOB_ID % 5000))
PORT2=$((26000 + SLURM_JOB_ID % 5000))

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
export VLLM_CACHE_ROOT="$STORE/vllm_cache"
export TORCHINDUCTOR_CACHE_DIR="$STORE/torchinductor_cache"
export TRITON_CACHE_DIR="$STORE/triton_cache"
cd "$SLURM_SUBMIT_DIR"
mkdir -p results logs

MERGED="$STORE/qwen35_maison/gptq-squad-lora-n$N"
INT4_BASE="$STORE/qwen35_maison/gptq-squad"
ADAPTER="$STORE/finetune_q35/lora-n$N"

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | N=$N | $(date)"
nvidia-smi

# 1. LoRA fusionné dans gptq-squad (surcoût GPU = 0)
vllm serve "$MERGED" --port "$PORT1" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 8192 \
    --language-model-only &
PID1=$!
trap 'kill $PID1 2>/dev/null || true' EXIT

until curl -s "localhost:$PORT1/health" > /dev/null; do
    if ! kill -0 $PID1 2>/dev/null; then echo "Serveur merged vLLM mort"; exit 1; fi
    sleep 10
done
echo "Serveur 1 (merged) prêt : $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

URL1="http://localhost:$PORT1/v1"
python -m rag.pipeline --backend api --llm "$MERGED" --api-url "$URL1" \
    --top-k 3 --n-questions 200 --tag q35-lora-merged-ref --out "$OUT"
python -m rag.pipeline --backend api --llm "$MERGED" --api-url "$URL1" \
    --top-k 2 --n-questions 200 --tag q35-lora-merged-k2 --out "$OUT"
python -m rag.pipeline --backend api --llm "$MERGED" --api-url "$URL1" \
    --top-k 1 --rerank-candidates 5 --n-questions 200 --tag q35-lora-merged-rr5-k1 --out "$OUT"
python -m rag.pipeline --backend api --llm "$MERGED" --api-url "$URL1" \
    --embed BAAI/bge-large-en-v1.5 --top-k 1 --rerank-candidates 5 --n-questions 200 \
    --tag q35-lora-merged-large-rr5-k1 --out "$OUT"

kill $PID1 2>/dev/null || true
wait $PID1 2>/dev/null || true
sleep 5

# 2. LoRA dynamique (--enable-lora) sur gptq-squad (mesure du surcoût Punica/LoRA)
vllm serve "$INT4_BASE" --port "$PORT2" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 8192 \
    --language-model-only \
    --enable-lora --max-lora-rank 16 \
    --lora-modules "q35-lora=$ADAPTER" &
PID2=$!
trap 'kill $PID2 2>/dev/null || true' EXIT

READY=1
until curl -s "localhost:$PORT2/health" > /dev/null; do
    if ! kill -0 $PID2 2>/dev/null; then
        echo "AVERTISSEMENT : LoRA dynamique non supporté sur vLLM 0.19.1 pour Qwen3.5 (linear_attn)."
        READY=0
        break
    fi
    sleep 10
done

if [ "$READY" = 1 ]; then
    echo "Serveur 2 (dynamic LoRA) prêt : $(date)"
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
    URL2="http://localhost:$PORT2/v1"
    python -m rag.pipeline --backend api --llm q35-lora --api-url "$URL2" \
        --top-k 3 --n-questions 200 --tag q35-lora-dyn-ref --out "$OUT"
    python -m rag.pipeline --backend api --llm q35-lora --api-url "$URL2" \
        --top-k 1 --rerank-candidates 5 --n-questions 200 --tag q35-lora-dyn-rr5-k1 --out "$OUT"
    kill $PID2 2>/dev/null || true
    wait $PID2 2>/dev/null || true
fi
echo "Fin : $(date)"
