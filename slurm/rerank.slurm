#!/bin/bash
# Reranker : FAISS ramène N passages candidats, un cross-encoder garde les TOPK meilleurs.
# On compare N = 0 (sans reranker), 10, 20 et 50 :
#   qualité (Recall@3, EM, F1) contre latence ajoutée avant le LLM (donc sur le TTFT).
# Un seul serveur vLLM (MoE INT4) pour les 4 variantes, pipeline seul (batch 1).
#
# RERANKER : modèle du cross-encoder, SUFFIX : ajouté au tag (un tag par modèle).
# bge-reranker-base (1er run, 16/12) fait BAISSER le Recall@3 sur SQuAD (0,87 -> 0,65) ;
# ms-marco-MiniLM-L6-v2 l'améliore (0,91 sur le même test) : c'est le défaut maintenant.
#
# Utilisation (ou slurm/run_rerank.sh) :
#   sbatch slurm/rerank.slurm
#   sbatch --export=ALL,RERANKER=BAAI/bge-reranker-base,SUFFIX= slurm/rerank.slurm   # 1er run
#   sbatch --export=ALL,RERANKER=Qwen/Qwen3-Reranker-0.6B,SUFFIX=-qwen3,NS=20,TOPK=1 slurm/rerank.slurm
#
# TOPK=1 : on n'envoie au LLM que le passage classé 1er par le reranker. Prompt plus
# court, donc prefill (TTFT) plus court : le reranker est rentable si son temps est
# inférieur au prefill économisé ET si le Recall@1 reste proche du Recall@3 de FAISS.
#SBATCH --job-name=rag_rerank
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/rerank_%j.out
#SBATCH --error=logs/rerank_%j.err

MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B-GPTQ-Int4}
OUT=results/pipeline_rerank.jsonl   # fichier propre à ce lot (pas de conflit Git)
RERANKER=${RERANKER:-cross-encoder/ms-marco-MiniLM-L6-v2}
SUFFIX=${SUFFIX--minilm}
NS=${NS:-10 20 50}   # N = 0 (sans reranker) déjà mesuré au 1er run
TOPK=${TOPK:-3}      # passages gardés après reranking ; ajouté au tag s'il ne vaut pas 3
KTAG=""; [ "$TOPK" != 3 ] && KTAG="-k$TOPK"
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

for N in $NS; do
    python -m rag.pipeline --backend api --llm "$MODEL" \
        --api-url "http://localhost:$PORT/v1" --top-k "$TOPK" --n-questions 200 \
        --rerank-candidates "$N" --reranker "$RERANKER" \
        --tag "vllm-moe-int4-rerank${N}${SUFFIX}${KTAG}" --out "$OUT"
done
