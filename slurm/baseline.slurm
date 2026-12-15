#!/bin/bash
#SBATCH --job-name=rag_baseline
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/rag_baseline_%j.out
#SBATCH --error=logs/rag_baseline_%j.err

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
cd "$SLURM_SUBMIT_DIR"

echo "Node: $(hostname) | Job: $SLURM_JOB_ID | $(date)"
nvidia-smi

python -m rag.eval_retrieval --index flat
python -m rag.eval_retrieval --index flat --gpu-index
python -m rag.pipeline --top-k 3 --n-questions 200 --tag hf-bf16
