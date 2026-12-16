#!/bin/bash
# Recherche vectorielle selon la taille de l'index : FAISS Flat (exacte) et IVF-PQ
# (approchée), sur CPU et sur GPU, de ~2k vrais passages jusqu'à 1M de vecteurs.
#SBATCH --job-name=rag_faiss
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/faiss_%j.out
#SBATCH --error=logs/faiss_%j.err

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
cd "$SLURM_SUBMIT_DIR"
# Utiliser tous les CPU du job pour l'index CPU (FAISS utilise OpenMP)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Tailles et types d'index modifiables, p. ex. SIZES="1000000" INDEXES="ivfpq"
SIZES=${SIZES:-"0 100000 1000000"}
INDEXES=${INDEXES:-"flat ivfpq"}

for N in $SIZES; do
    for INDEX in $INDEXES; do
        python -m rag.eval_retrieval --index $INDEX --n-random $N --out results/faiss_scaling.jsonl
        python -m rag.eval_retrieval --index $INDEX --n-random $N --gpu-index --out results/faiss_scaling.jsonl
    done
done
