#!/bin/bash
# Mesure de Qwen4 fine-tuné (LoRA fusionné, puis Q4_K_M avec notre imatrix) dans les mêmes
# conditions que la quantification maison (config de référence, 195 questions), pour le
# comparer directement à llamacpp-qwen4-quant-imat (même quantification, sans fine-tuning).
# Le fichier vient de slurm/finetune.slurm.
# Utilisation : ./slurm/run_qwen4_lora.sh <N> [id du job de fine-tuning, pour attendre sa fin]
#   CONFIGS=1 ./slurm/run_qwen4_lora.sh <N>   les 3 configs retenues (pro-TTFT, pro-TPOT, mid,
#   mêmes réglages que run_qwen4_configs.sh série 4, pipeline seul) au lieu de la référence
# Après coup : python -m rag.configs results/quant_qwen4.jsonl --ref llamacpp-qwen4-quant-imat
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
N=${1:?nombre d\'exemples du fine-tuning}
DEP=""; [ -n "$2" ] && DEP="--dependency=afterok:$2"

export HF_MODEL=Qwen/Qwen4-35B-A3B
export OUT=results/quant_qwen4.jsonl
export PIPELINE_ONLY=1
export EXTRA_ARGS="--cache-ram 0 --lazy-mode off"  # comme toutes les mesures Qwen4
export GGUF="maison/Qwen4-35B-A3B-lora-n$N-Q4_K_M-imat.gguf"   # contient aussi la couche MTP
BASE="$EXTRA_ARGS"
lancer() {  # $1 = suffixe du tag, $2 = options du serveur en plus, $3 = options du pipeline
    TAG="llamacpp-qwen4-quant-lora-n$N$1" EXTRA_ARGS="$BASE $2" PIPE_ARGS="$3" \
        sbatch --export=ALL --time=01:00:00 --job-name="q4-lora$1" $DEP slurm/llamacpp.slurm
}
RR1="--rerank-candidates 20 --top-k 1"         # reranker MiniLM, 1 seul passage envoyé
MTP="--spec-type draft-mtp --spec-draft-n-max"  # + nombre de tokens proposés d'avance

if [ -z "$CONFIGS" ]; then
    lancer ""  ""  ""                                  # référence (k = 3)
else
    lancer -cfg-ttft "--ubatch-size 1024" "$RR1"      # pro-TTFT
    lancer -cfg-tpot "$MTP 3"             ""          # pro-TPOT
    lancer -cfg-mid  "$MTP 2"             "$RR1"      # mid
fi
