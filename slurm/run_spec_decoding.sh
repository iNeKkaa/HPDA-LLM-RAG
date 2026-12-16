#!/bin/bash
# Soumet le lot « speculative decoding MTP » (2 jobs A100, ~40 min chacun).
# La tête MTP de Qwen3.5 propose 1 ou 3 tokens d'avance, que le modèle vérifie en une
# passe : moins de passes par token généré, donc un TPOT plus bas pour 1 utilisateur.
# Pipeline + test de charge complet, comparable au run sans MTP (tag vllm-moe-int4).
# Résultats : results/pipeline_spec.jsonl et results/bench/vllm-moe-int4-mtp*_c*_r*.json
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
for N in 1 3; do
    # JSON sans espace : il passe tel quel dans $EXTRA_ARGS du job
    export MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 TAG=vllm-moe-int4-mtp$N OUT=results/pipeline_spec.jsonl
    export EXTRA_ARGS="--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":$N}"
    sbatch --export=ALL slurm/vllm.slurm
done
echo "Suivi : squeue -u \$USER   |   résumé une fois fini : python -m rag.summarize | grep mtp"
