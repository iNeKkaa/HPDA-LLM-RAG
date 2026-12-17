#!/bin/bash
# Quantification maison de Qwen4 : mesure des trois versions Q4_K_M avec la config de
# référence (k = 3, pipeline RAG, 1 utilisateur, 195 questions mesurées).
#   - unsloth : preset UD-Q4_K_M (remesuré dans la même série, pour comparer à conditions égales) ;
#   - imat    : notre quantification avec l'imatrix calibrée sur SQuAD train ;
#   - nocal   : notre quantification sans imatrix (arrondi naïf).
# Les fichiers maison viennent de slurm/quantize_qwen4.slurm.
# Utilisation : ./slurm/run_qwen4_quant.sh [id du job de quantification, pour attendre sa fin]
# Résultats : results/quant_qwen4.jsonl et results/answers/llamacpp-qwen4-quant-*.jsonl
# Après coup : python -m rag.configs results/quant_qwen4.jsonl --ref llamacpp-qwen4-quant-unsloth
set -e
cd "$(dirname "$0")/.."
mkdir -p logs

export HF_MODEL=Qwen/Qwen4-35B-A3B
export OUT=results/quant_qwen4.jsonl
export PIPELINE_ONLY=1
export EXTRA_ARGS="--cache-ram 0 --lazy-mode off"  # comme toutes les mesures Qwen4
DEP=""; [ -n "$1" ] && DEP="--dependency=afterok:$1"

lancer() {  # $1 = suffixe du tag, $2 = fichier GGUF (relatif à $STORE/gguf)
    GGUF="$2" TAG="llamacpp-qwen4-quant-$1" \
        sbatch --export=ALL --time=01:00:00 --job-name="q4-$1" $DEP slurm/llamacpp.slurm
}

lancer unsloth UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
lancer imat    maison/Qwen4-35B-A3B-Q4_K_M-imat.gguf
lancer nocal   maison/Qwen4-35B-A3B-Q4_K_M-nocal.gguf
