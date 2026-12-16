#!/bin/bash
#SBATCH --job-name=rag_baseline
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rag_baseline_%j.out
#SBATCH --error=logs/rag_baseline_%j.err

module purge
module load python/3.10.8
source "$STORE/rag_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
cd "$SLURM_SUBMIT_DIR"

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | $(date)"
nvidia-smi

python -m rag.eval_retrieval --index flat
python -m rag.eval_retrieval --index flat --gpu-index
# Référence naïve : 7B dense avec transformers seul, BF16, batch 1
python -m rag.pipeline --backend hf --llm Qwen/Qwen2.5-7B-Instruct --top-k 3 --n-questions 200 --tag hf-7b-bf16
