#!/bin/bash
# Choice of the embedding model: quality (Recall@k, MRR) vs latency for
# bge-small (33M params), bge-base (110M) and bge-large (335M), FAISS Flat on GPU.
# Runs on A100 (default) and on T4 (GPU architecture comparison):
#   sbatch slurm/retrieval_models.slurm
#   sbatch -p viz --gres=gpu:t4:1 --cpus-per-task=8 --mem=32G slurm/retrieval_models.slurm
#SBATCH --job-name=rag_embed
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # FT3 rule: 32 CPUs per GPU
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/embed_%j.out
#SBATCH --error=logs/embed_%j.err

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
cd "$SLURM_SUBMIT_DIR"

for M in small base large; do
    python -m rag.eval_retrieval --embed "BAAI/bge-$M-en-v1.5" --index flat --gpu-index \
        --out results/retrieval_models.jsonl
done
