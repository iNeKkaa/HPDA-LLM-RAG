#!/bin/bash
# Quantification INT4 maison de Qwen3.5-35B-A3B (BF16 -> GPTQ calibré SQuAD ou RTN naïf).
# Utilise l'environnement dédié $LUSTRE/quant_venv (llmcompressor 0.14.0.1), puis vérifie
# la compatibilité du checkpoint généré avec vLLM 0.19.1 ($STORE/rag_venv).
#SBATCH --job-name=q35-quant
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=logs/quantize_q35_%j.out
#SBATCH --error=logs/quantize_q35_%j.err

set -euo pipefail
MODE=${MODE:?MODE requis (gptq ou rtn)}
OUTDIR=${OUTDIR:?OUTDIR requis}
CALIB=${CALIB:-$STORE/qwen35_maison/calib_squad.txt}
NUM_SAMPLES=${NUM_SAMPLES:-256}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-1024}

module purge
module load python/3.10.8
source "$LUSTRE/quant_venv/bin/activate"
export HF_HOME="$STORE/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs "$OUTDIR"

echo "Nœud : $(hostname) | Job : $SLURM_JOB_ID | Mode : $MODE | Sortie : $OUTDIR | $(date)"
nvidia-smi

# Note : en mode offline, save_mtp_tensors_to_checkpoint peut échouer après avoir écrit
# les poids principaux ; on assure donc la copie du tokenizer depuis le cache BF16 local.
time python -m rag.quantize_qwen35 \
    --mode "$MODE" \
    --out "$OUTDIR" \
    --calib "$CALIB" \
    --num-samples "$NUM_SAMPLES" \
    --max-seq-len "$MAX_SEQ_LEN" || true

SNAP=$(echo "$STORE"/hf_cache/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/* | awk '{print $1}')
for f in chat_template.jinja merges.txt preprocessor_config.json tokenizer.json tokenizer_config.json video_preprocessor_config.json vocab.json; do
    if [ ! -e "$OUTDIR/$f" ] && [ -e "$SNAP/$f" ]; then
        cp -L "$SNAP/$f" "$OUTDIR/$f"
    fi
done

echo "Validation avec compressed-tensors / vLLM 0.19.1 (\$STORE/rag_venv) :"
"$STORE/rag_venv/bin/python" -c "
import json
from compressed_tensors.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
cfg = json.load(open('$OUTDIR/config.json'))
QuantizationConfig.model_validate(cfg['quantization_config'])
ct = CompressedTensorsConfig.from_config(cfg['quantization_config'])
print('Validation OK :', list(ct.target_scheme_map.keys()))
"
du -sh "$OUTDIR"
echo "Fin : $(date)"
