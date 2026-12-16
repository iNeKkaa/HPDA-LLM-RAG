#!/bin/bash
# Soumet le lot « reranker » (1 job A100, ~40 min).
# Résultats : results/pipeline_rerank.jsonl et results/answers/vllm-moe-int4-rerank*-minilm.jsonl
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
source "$STORE/rag_venv/bin/activate"
HF_HOME="$STORE/hf_cache" hf download cross-encoder/ms-marco-MiniLM-L6-v2 > /dev/null   # modèle du reranker
sbatch slurm/rerank.slurm
echo "Suivi : squeue -u \$USER   |   résumé une fois fini : python -m rag.summarize | grep rerank"
