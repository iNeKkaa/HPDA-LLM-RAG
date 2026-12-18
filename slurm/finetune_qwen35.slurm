#!/bin/bash
# Fine-tuning LoRA de Qwen3.5-35B-A3B sur SQuAD train (2×A100), puis fusion directe dans
# notre checkpoint INT4 maison gptq-squad (les 100 matrices d'attention y sont restées en BF16).
# Copie d'abord les poids BF16 (70 Go) sur le NVMe local ($TMPDIR) pour éviter le goulot mmap NFS.
#SBATCH --job-name=q35-lora
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=logs/finetune_q35_%j.out
#SBATCH --error=logs/finetune_q35_%j.err

set -euo pipefail
N=${N:-4000}

module purge
module load python/3.10.8
source "$LUSTRE/quant_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
export HF_DATASETS_CACHE="$STORE/hf_cache/datasets"
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs "$STORE/finetune_q35" "$STORE/qwen35_maison"

BF16_SNAP=$(echo "$STORE"/hf_cache/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/* | awk '{print $1}')
LOCAL_MODEL="$TMPDIR/qwen35_bf16"
ADAPTER="$STORE/finetune_q35/lora-n$N"
INT4_BASE="$STORE/qwen35_maison/gptq-squad"
MERGED="$STORE/qwen35_maison/gptq-squad-lora-n$N"

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | N=$N | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h "$TMPDIR" | tail -1

echo "Copie du modèle BF16 (70 Go) vers le NVMe local ($LOCAL_MODEL)..."
mkdir -p "$LOCAL_MODEL"
time find "$BF16_SNAP" -maxdepth 1 \( -type f -o -type l \) -print0 | xargs -0 -P 4 -I{} cp -L "{}" "$LOCAL_MODEL/"
df -h "$TMPDIR" | tail -1

time python -m rag.finetune_qwen35 train --model "$LOCAL_MODEL" --out "$ADAPTER" --n "$N"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

rm -rf "$MERGED"
time python -m rag.finetune_qwen35 merge --model "$INT4_BASE" --adapter "$ADAPTER" --out "$MERGED"

echo "Validation du modèle fusionné INT4 + LoRA dans vLLM 0.19.1 :"
"$STORE/rag_venv/bin/python" -c "
import json
from compressed_tensors.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
cfg = json.load(open('$MERGED/config.json'))
QuantizationConfig.model_validate(cfg['quantization_config'])
ct = CompressedTensorsConfig.from_config(cfg['quantization_config'])
print('Validation OK :', list(ct.target_scheme_map.keys()))
"
ls -lh "$ADAPTER" "$MERGED"
echo "Fin : $(date)"
