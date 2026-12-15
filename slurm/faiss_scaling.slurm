#!/bin/bash
# Vector search vs index size: FAISS Flat (exact) and IVF-PQ (approximate),
# on CPU and on GPU, from ~2k real passages up to 1M vectors.
#SBATCH --job-name=rag_faiss
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # FT3 rule: 32 CPUs per GPU
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/faiss_%j.out
#SBATCH --error=logs/faiss_%j.err

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
cd "$SLURM_SUBMIT_DIR"

for N in 0 100000 1000000; do
    for INDEX in flat ivfpq; do
        python -m rag.eval_retrieval --index $INDEX --n-random $N --out results/faiss_scaling.jsonl
        python -m rag.eval_retrieval --index $INDEX --n-random $N --gpu-index --out results/faiss_scaling.jsonl
    done
done
