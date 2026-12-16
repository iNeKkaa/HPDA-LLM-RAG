#!/bin/bash
# Nsight Systems sur un serveur vLLM en service normal (CUDA graphs, pas d'eager) :
# où passe le TTFT d'une requête RAG ? Calcul GPU, GPU qui attend le CPU entre deux
# noyaux, ou temps hors du GPU (HTTP, tokenisation, ordonnancement).
# Question de départ : le MoE a 100 ms de TTFT pour ~62 ms de noyaux (profilage PyTorch),
# alors que le 7B a 51 ms pour 49 ms. Où partent les ~40 ms ?
#
# nsys launch démarre le serveur sous Nsight sans enregistrer ; nsys start / stop
# n'enregistre que les requêtes mesurées (pas le chargement du modèle).
#
# Utilisation :
#   sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=vllm-moe-int4 slurm/nsys_vllm.slurm
#   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-7B-Instruct,TAG=vllm-7b-bf16 slurm/nsys_vllm.slurm
#SBATCH --job-name=rag_nsys
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/nsys_%j.out
#SBATCH --error=logs/nsys_%j.err

MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B-GPTQ-Int4}
TAG=${TAG:-vllm-moe-int4}
PORT=$((20000 + SLURM_JOB_ID % 10000))
NSYS=/opt/cesga/2020/software/Core/cuda/12.8.0/bin/nsys   # sans charger le module CUDA
SESSION=rag$SLURM_JOB_ID
OUTDIR="$STORE/profiles/nsys_$TAG"   # traces brutes (volumineuses) hors du dépôt

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
export VLLM_CACHE_ROOT="$STORE/vllm_cache"
export TORCHINDUCTOR_CACHE_DIR="$STORE/torchinductor_cache"
export TRITON_CACHE_DIR="$STORE/triton_cache"
# Moteur vLLM dans le processus du serveur : sous nsys, le processus EngineCore
# lancé à part restait bloqué au démarrage (GPU vide, 30 min sans log)
export VLLM_ENABLE_V1_MULTIPROCESSING=0
cd "$SLURM_SUBMIT_DIR"
rm -rf "$OUTDIR"; mkdir -p "$OUTDIR"

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | Modèle : $MODEL | $(date)"

# --cuda-graph-trace=node : chaque noyau d'un CUDA graph apparaît sur la frise
# --trace-fork-before-exec : suivre le processus EngineCore lancé par vLLM
# --no-enable-prefix-caching : chaque requête refait tout son prefill
"$NSYS" launch --session-new="$SESSION" --trace=cuda,nvtx --cuda-graph-trace=node \
    --trace-fork-before-exec=true \
    vllm serve "$MODEL" --port "$PORT" --gpu-memory-utilization 0.85 --max-model-len 8192 \
    --no-enable-prefix-caching &
SERVER_PID=$!
trap '"$NSYS" shutdown --session="$SESSION" 2>/dev/null; kill $SERVER_PID 2>/dev/null' EXIT

until curl -s "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur vLLM est mort"; exit 1; fi
    sleep 10
done
echo "Serveur prêt : $(date)"

URL="http://localhost:$PORT/v1"
# Échauffement, non enregistré
python -m rag.profile_requests --api-url "$URL" --model "$MODEL" --phase prefill --repeat 10

"$NSYS" start --session="$SESSION" --output="$OUTDIR/prefill"
# 20 requêtes de prefill (1 token généré), espacées d'une seconde
python -m rag.profile_requests --api-url "$URL" --model "$MODEL" --phase prefill --repeat 20 --pause 1 \
    | tee "$OUTDIR/client.txt"
"$NSYS" stop --session="$SESSION"

"$NSYS" export --type=sqlite --output="$OUTDIR/prefill.sqlite" "$OUTDIR/prefill.nsys-rep"
python -m rag.gpu_gaps "$OUTDIR/prefill.sqlite" --client "$OUTDIR/client.txt" --tag "$TAG"
