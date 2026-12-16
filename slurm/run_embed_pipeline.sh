#!/bin/bash
# Lot B4 : modèle d'embedding plus gros dans le pipeline complet (2 jobs A100, ~20 min).
# bge-small (référence, déjà mesurée : tag vllm-moe-int4) contre bge-base et bge-large :
# le Recall@3 et le F1 montent-ils assez pour justifier les ms ajoutées avant le premier token ?
# Pipeline seul (pas de test de charge : le LLM est le même que dans la référence).
# Résultats : results/pipeline_embed.jsonl, results/answers/vllm-moe-int4-embed-*.jsonl
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
for SIZE in base large; do
    export MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 TAG=vllm-moe-int4-embed-$SIZE \
           OUT=results/pipeline_embed.jsonl EMBED=BAAI/bge-$SIZE-en-v1.5 PIPELINE_ONLY=1
    sbatch --export=ALL slurm/vllm.slurm
done
echo "Suivi : squeue -u \$USER   |   résumé une fois fini : python -m rag.summarize | grep embed"
