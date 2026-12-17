#!/bin/bash
# Quantification maison de Qwen4 en INT4 (Q4_K_M), à partir des poids BF16, au lieu du
# preset unsloth UD-Q4_K_M. Deux variantes, pour séparer l'effet de la calibration :
#   - maison-imat : avec NOTRE matrice d'importance, calculée sur des prompts RAG SQuAD (train) ;
#   - maison-nocal : sans imatrix (quantification « naïve », mêmes formats partout).
# Le preset unsloth sert de référence (même famille Q4_K_M, mais imatrix et choix de
# formats par couche faits par unsloth sur leurs propres données).
#
# Entrée : $STORE/gguf/BF16/ (3 fichiers, 112,8 Go : transformer 71,8 Go + table Engram 41 Go).
# Sortie : $STORE/gguf/maison/ (~33 Go par variante).
# Ensuite, chaque variante passe dans llamacpp.slurm comme les autres GGUF (voir README).
#
# Utilisation : sbatch slurm/quantize_qwen4.slurm
#SBATCH --job-name=q4-quant
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32  # règle FT3 : 32 CPU par GPU
#SBATCH --mem=200G          # le BF16 (113 Go) est lu en RAM
#SBATCH --time=03:00:00
#SBATCH --output=logs/quantize_%j.out
#SBATCH --error=logs/quantize_%j.err

set -e
module purge
module load python/3.10.8 gcc/12.3.0 cuda/12.8.0  # environnement d'exécution du build llama.cpp
export HF_HOME="$STORE/hf_cache"
cd "$SLURM_SUBMIT_DIR"

BIN="$STORE/llama.cpp/build/bin"
SRC="$STORE/gguf/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf"  # les autres morceaux suivent
OUTDIR="$STORE/gguf/maison"
mkdir -p "$OUTDIR"
echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | $(date)"

# 1. Texte de calibration : 400 prompts RAG au format du pipeline (~200k tokens).
source "$STORE/rag_venv/bin/activate"
python -m rag.calib --out "$OUTDIR/calib.txt" --n 400

# 2. Matrice d'importance sur le modèle BF16. 70 Go de poids ne tiennent pas dans les 40 Go
# de l'A100 : -ngl 99 met les couches sur GPU, --n-cpu-moe 99 laisse les experts en RAM
# (calculés par le CPU), comme pour un gros MoE sur petit GPU. --lazy-mode off : table
# Engram en RAM. --load-mode none : lecture du fichier en une fois au lieu de mmap (avec des
# experts sur CPU, le mmap depuis le Store réseau chargeait ~1,5 Go/min, 1er essai abandonné).
# 200 morceaux de 512 tokens suffisent (la valeur usuelle est 100-200).
time "$BIN/llama-imatrix" -m "$SRC" -f "$OUTDIR/calib.txt" -o "$OUTDIR/imatrix-squad.gguf" \
    -c 512 --chunks 200 -ngl 99 --n-cpu-moe 99 --lazy-mode off --load-mode none -t 32

# 3. Quantification Q4_K_M, avec puis sans imatrix. Le dernier argument est le nombre de threads.
time "$BIN/llama-quantize" --imatrix "$OUTDIR/imatrix-squad.gguf" "$SRC" \
    "$OUTDIR/Qwen4-35B-A3B-Q4_K_M-imat.gguf" Q4_K_M 32
time "$BIN/llama-quantize" "$SRC" "$OUTDIR/Qwen4-35B-A3B-Q4_K_M-nocal.gguf" Q4_K_M 32

ls -l "$OUTDIR"
echo "Fin : $(date)"
