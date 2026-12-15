#!/bin/bash
# Vector search vs index size: FAISS Flat (exact) and IVF-PQ (approximate),
# on CPU and on GPU, from ~2k real passages up to 1M vectors.
#SBATCH --job-name=rag_faiss
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # FT3 rule: 32 CPUs per GPU
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/faiss_%j.out
#SBATCH --error=logs/faiss_%j.err

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
cd "$SLURM_SUBMIT_DIR"
# Use every CPU of the job for the CPU index (FAISS uses OpenMP)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Index sizes and types can be overridden, e.g. SIZES="1000000" INDEXES="ivfpq"
SIZES=${SIZES:-"0 100000 1000000"}
INDEXES=${INDEXES:-"flat ivfpq"}

for N in $SIZES; do
    for INDEX in $INDEXES; do
        python -m rag.eval_retrieval --index $INDEX --n-random $N --out results/faiss_scaling.jsonl
        python -m rag.eval_retrieval --index $INDEX --n-random $N --gpu-index --out results/faiss_scaling.jsonl
    done
done
