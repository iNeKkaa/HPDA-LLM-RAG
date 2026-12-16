#!/bin/bash
# Même expérience que vllm.slurm, avec SGLang comme moteur de service.
# Le serveur tourne dans son propre environnement ($STORE/sglang_venv) ; le côté client
# (pipeline RAG + test de charge) est exactement le même que pour vLLM, donc la
# comparaison des moteurs est équitable.
#
# Utilisation :
#   sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=sglang-moe-int4 slurm/sglang.slurm
#SBATCH --job-name=rag_sglang
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sglang_%j.out
#SBATCH --error=logs/sglang_%j.err

MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B-GPTQ-Int4}
TP=${TP:-1}
TAG=${TAG:-sglang}
# Options serveur supplémentaires. Les checkpoints GPTQ stockent leurs échelles en FP16 et le
# kernel MoE de SGLang refuse alors les activations BF16 : utiliser EXTRA_ARGS="--dtype float16"
# et SGLANG_MAMBA_CONV_DTYPE=float16 (état de conv de l'attention linéaire, BF16 par défaut).
EXTRA_ARGS=${EXTRA_ARGS:-}
PORT=$((20000 + SLURM_JOB_ID % 10000))

module purge
module load python/3.10.8
# SGLang compile certains kernels au démarrage (JIT, C++20) : il lui faut un nvcc récent,
# celui par défaut sur FT3 est CUDA 11.2.
module load cuda/12.8.0
export HF_HOME="$STORE/hf_cache"
# Caches des kernels JIT (flashinfer, triton...) hors du petit HOME et du TMPDIR propre au job
export XDG_CACHE_HOME="$STORE/xdg_cache"
export TRITON_CACHE_DIR="$STORE/triton_cache"
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/bench

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | Modèle : $MODEL | TP : $TP | $(date)"
nvidia-smi

# Serveur, dans l'environnement SGLang. mem-fraction-static joue le rôle du
# gpu-memory-utilization de vLLM : on laisse de la place au modèle d'embedding + FAISS.
"$STORE/sglang_venv/bin/python" -m sglang.launch_server --model-path "$MODEL" \
    --port "$PORT" --tp "$TP" \
    --mem-fraction-static 0.80 \
    --context-length 8192 $EXTRA_ARGS &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

until curl -s "localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur SGLang est mort"; exit 1; fi
    sleep 10
done
echo "Serveur prêt : $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

# Côté client : même environnement et mêmes outils que pour les exécutions vLLM
source "$STORE/rag_venv/bin/activate"

# 1. Pipeline RAG, une requête à la fois
python -m rag.pipeline --backend api --llm "$MODEL" \
    --api-url "http://localhost:$PORT/v1" --top-k 3 --n-questions 200 --tag "$TAG"

# 2. Test de charge avec le même client que pour vLLM (completions compatibles OpenAI)
# Ne pas lancer le test de charge sur un serveur mort (il sauvegarderait des résultats vides)
if ! kill -0 $SERVER_PID 2>/dev/null; then echo "Le serveur SGLang est mort pendant l'exécution RAG"; exit 1; fi

BENCH="vllm bench serve --backend openai --model $MODEL --port $PORT --dataset-name random
       --random-input-len 700 --random-output-len 64 --ignore-eos"

$BENCH --num-prompts 64 --max-concurrency 16 --seed 999   # échauffement, non sauvegardé

for REP in 1 2 3; do
    for C in 1 4 16 32 64; do
        $BENCH --num-prompts $((C * 8)) --max-concurrency "$C" --seed $((REP * 100 + C)) \
            --save-result --result-dir results/bench \
            --result-filename "${TAG}_c${C}_r${REP}.json"
    done
done
