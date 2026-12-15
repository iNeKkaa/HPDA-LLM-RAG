"""Retrieval-only benchmark: quality (Recall@k, MRR) and latency.

Example:
  python -m rag.eval_retrieval --embed BAAI/bge-small-en-v1.5 --index flat --gpu-index
"""
import argparse
import json
import time

import numpy as np
import torch

from rag.data import load_squad_rag
from rag.metrics import recall_at_k, reciprocal_rank
from rag.retriever import Retriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--index", default="flat", choices=["flat", "ivfpq"])
    ap.add_argument("--gpu-index", action="store_true")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--n-questions", type=int, default=1000)
    ap.add_argument("--distractors", type=int, default=0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="results/retrieval.jsonl")
    a = ap.parse_args()

    passages, queries = load_squad_rag(a.n_questions, a.distractors)
    r = Retriever(a.embed, fp16=not a.no_fp16, index_type=a.index, use_gpu_index=a.gpu_index)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    r.build(passages)
    build_s = time.perf_counter() - t0

    embed_lat, search_lat, recalls, mrr = [], [], {1: [], 5: [], 10: []}, []
    for q in queries:  # batch 1 = interactive scenario
        torch.cuda.synchronize(); t = time.perf_counter()
        e = r.embed([q["question"]], is_query=True)
        torch.cuda.synchronize(); embed_lat.append(time.perf_counter() - t)
        t = time.perf_counter()
        _, ids = r.search(e, a.k)
        search_lat.append(time.perf_counter() - t)
        ret = ids[0].tolist()
        for k in recalls:
            recalls[k].append(recall_at_k(ret, q["gold_pid"], k))
        mrr.append(reciprocal_rank(ret, q["gold_pid"]))

    res = {
        "embed_model": a.embed, "index": a.index, "gpu_index": a.gpu_index,
        "fp16": not a.no_fp16, "n_passages": len(passages), "n_queries": len(queries),
        "index_build_s": build_s,
        **{f"recall@{k}": float(np.mean(v)) for k, v in recalls.items()},
        "mrr@10": float(np.mean(mrr)),
        "embed_p50_ms": 1e3 * float(np.percentile(embed_lat, 50)),
        "embed_p95_ms": 1e3 * float(np.percentile(embed_lat, 95)),
        "search_p50_ms": 1e3 * float(np.percentile(search_lat, 50)),
        "search_p95_ms": 1e3 * float(np.percentile(search_lat, 95)),
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
        "gpu": torch.cuda.get_device_name(0),
    }
    print(json.dumps(res, indent=2))
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
