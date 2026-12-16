#!/bin/bash
# Soumet le lot « top-k + cache de préfixe » (2 jobs A100, ~30 min chacun).
# À lancer depuis la racine du dépôt, sur FT3, après ./slurm/setup_env.sh.
# Résultats : results/pipeline_topk_prefix.jsonl et results/answers/vllm-moe-int4-k*.jsonl
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
sbatch --export=ALL,PREFIX_CACHE=1 slurm/topk_prefix.slurm
sbatch --export=ALL,PREFIX_CACHE=0 slurm/topk_prefix.slurm
echo "Suivi : squeue -u \$USER   |   résumé une fois fini : python -m rag.summarize"
