#!/bin/bash
# Soumet le lot « reranker » (1 job A100, ~40 min).
# Les variables RERANKER, SUFFIX, NS, TOPK sont transmises au job (voir slurm/rerank.slurm).
#   ./slurm/run_rerank.sh                                                     # MiniLM, N = 10 20 50
#   RERANKER=Qwen/Qwen3-Reranker-0.6B SUFFIX=-qwen3 NS=20 TOPK=1 ./slurm/run_rerank.sh
# Résultats : results/pipeline_rerank.jsonl et results/answers/vllm-moe-int4-rerank*.jsonl
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
source "$STORE/rag_venv/bin/activate"
export RERANKER=${RERANKER:-cross-encoder/ms-marco-MiniLM-L6-v2}
HF_HOME="$STORE/hf_cache" hf download "$RERANKER" > /dev/null   # les nœuds GPU n'ont pas Internet
sbatch --export=ALL slurm/rerank.slurm
echo "Suivi : squeue -u \$USER   |   résumé une fois fini : python -m rag.summarize | grep rerank"
