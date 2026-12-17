#!/bin/bash
# Fine-tuning LoRA de Qwen4 sur SQuAD (rag/finetune.py), puis fusion de l'adaptateur.
# Le modèle BF16 complet (70 Go de couches + 41 Go de table Engram) est réparti sur 4 A100
# de 40 Go (device_map="auto", 36 Gio de poids par GPU, le reste pour les activations).
# Les poids HF sont sur le scratch Lustre (le Store n'a plus la place).
#
# Utilisation :
#   sbatch --export=ALL,N=32 slurm/finetune.slurm   # essai rapide (chargement, mémoire, vitesse)
#   sbatch slurm/finetune.slurm                      # entraînement complet (4000 exemples)
#SBATCH --job-name=q4-lora
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --output=logs/finetune_%j.out
#SBATCH --error=logs/finetune_%j.err

set -e
N=${N:-4000}
module purge
module load spack/system python/3.14.0  # venv de fine-tuning (transformers >= 5.26)
source "$LUSTRE/ft_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"  # datasets SQuAD déjà en cache
cd "$SLURM_SUBMIT_DIR"

MODEL=$(ls -d "$LUSTRE"/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/* | head -1)
OUT="$LUSTRE/finetune/lora-n$N"
echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | N=$N | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv

time python -m rag.finetune train --model "$MODEL" --out "$OUT" --n "$N"
nvidia-smi --query-gpu=memory.used --format=csv
# Fusion seulement pour l'entraînement complet (l'essai rapide ne vérifie que l'entraînement)
if [ "$N" -ge 1000 ]; then
    time python -m rag.finetune merge --model "$MODEL" --adapter "$OUT" --out "$OUT-merged"
fi
echo "Fin : $(date)"
