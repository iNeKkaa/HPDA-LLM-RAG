#!/bin/bash
# Chaîne complète du fine-tuning de Qwen4, dans un seul job :
#   1. téléchargement des poids HF BF16 (113,7 Go) sur le disque local du nœud ;
#   2. entraînement LoRA sur SQuAD train (rag/finetune.py train) ;
#   3. fusion de l'adaptateur dans les poids (rag/finetune.py merge) ;
#   4. conversion en GGUF BF16 (convertisseur de llama.cpp, qui gère Qwen4) ;
#   5. quantification Q4_K_M avec NOTRE imatrix SQuAD (calculée sur le modèle d'origine par
#      quantize_qwen4.slurm : le fine-tuning ne touche que l'attention, l'importance des
#      poids des experts ne change pas) ;
#   6. copie du GGUF INT4 (~33 Go) dans $STORE/gguf/maison/.
#
# Pourquoi le disque local du nœud ($TMPDIR, 780 Go de NVMe) : les poids HF, le modèle fusionné
# et le GGUF BF16 font ~340 Go en tout, plus que ce qu'il reste sur le Store (500 Go) ou
# sur Lustre (~50 Go). Ils sont effacés à la fin du job ; seuls l'adaptateur LoRA et le
# GGUF INT4 sont gardés. Le téléchargement prend ~2 min (réseau de FT3).
#
# Les couches BF16 (~68 Gio) sont réparties sur 2 A100 de 40 Go (couches 0-19 / 20-39, ~34 Gio
# chacune) et la table Engram (41 Go) reste en RAM CPU (rag/finetune.py, device_map_2gpu).
# 2 GPU plutôt que 4 : les nœuds à 4 GPU et plus sont rares sur FT3 (attente de plusieurs heures).
#
# Utilisation :
#   sbatch --export=ALL,N=32 slurm/finetune.slurm   # essai rapide : toute la chaîne sur 32 exemples
#   sbatch slurm/finetune.slurm                      # entraînement complet (4000 exemples)
#SBATCH --job-name=q4-lora
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=64  # règle FT3 : 32 CPU par GPU jusqu’à 2 GPU (12 par GPU à partir de 4)
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=logs/finetune_%j.out
#SBATCH --error=logs/finetune_%j.err

set -e
N=${N:-4000}
module purge
module load spack/system python/3.14.0  # venv de fine-tuning (transformers >= 5.26)
source "$LUSTRE/ft_venv/bin/activate"
export HF_DATASETS_CACHE="$STORE/hf_cache/datasets"  # SQuAD déjà en cache
export PYTORCH_ALLOC_CONF=expandable_segments:True  # limite la fragmentation de la mémoire GPU
cd "$SLURM_SUBMIT_DIR"
echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | N=$N | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h "$TMPDIR" | tail -1

MODEL="$TMPDIR/Qwen4-35B-A3B"
ADAPTER="$STORE/finetune/lora-n$N"   # petit : on le garde
MERGED="$TMPDIR/merged"
GGUF_BF16="$TMPDIR/Qwen4-35B-A3B-lora-n$N-BF16.gguf"
GGUF_Q4="$STORE/gguf/maison/Qwen4-35B-A3B-lora-n$N-Q4_K_M-imat.gguf"
mkdir -p "$STORE/finetune"

# 1. Poids HF (HF_HUB_DISABLE_XET : le protocole xet échoue en écriture sur ce cluster)
time HF_HUB_DISABLE_XET=1 hf download Qwen/Qwen4-35B-A3B --local-dir "$MODEL" --max-workers 16

# 2-3. Entraînement puis fusion
time python -m rag.finetune train --model "$MODEL" --out "$ADAPTER" --n "$N"
nvidia-smi --query-gpu=memory.used --format=csv
time python -m rag.finetune merge --model "$MODEL" --adapter "$ADAPTER" --out "$MERGED"
rm -rf "$MODEL/.cache"

# 4. Conversion en GGUF BF16 (gguf-py du même dépôt llama.cpp que le convertisseur)
export PYTHONPATH="$STORE/llama.cpp/gguf-py"
time python "$STORE/llama.cpp/convert_hf_to_gguf.py" \
    "$MERGED" --outtype bf16 --outfile "$GGUF_BF16"

# 5. Quantification avec notre imatrix (binaires llama.cpp : leur environnement de modules)
module purge
# purge garde spack/system (module « collant ») : on revient explicitement sur l'arborescence
# cesga/2020, sinon gcc/12.3.0 et cuda/12.8.0 sont introuvables (échec du job 12709310)
module load cesga/2020 python/3.10.8 gcc/12.3.0 cuda/12.8.0
# (si l'imatrix n'est pas encore prête, l'essai rapide quantifie sans : il ne teste que la chaîne)
IMAT="$STORE/gguf/maison/imatrix-squad.gguf"
QARGS=""; [ -f "$IMAT" ] && QARGS="--imatrix $IMAT"
time "$STORE/llama.cpp/build/bin/llama-quantize" $QARGS \
    "$GGUF_BF16" "$TMPDIR/q4.gguf" Q4_K_M 64

# 6. On garde le GGUF INT4 de l'entraînement complet seulement
if [ "$N" -ge 1000 ]; then
    cp "$TMPDIR/q4.gguf" "$GGUF_Q4"
    ls -l "$GGUF_Q4"
fi
echo "Fin : $(date)"
