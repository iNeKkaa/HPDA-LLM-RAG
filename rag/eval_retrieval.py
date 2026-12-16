"""Benchmark de la partie recherche seule : qualité et latence.

Les requêtes sont envoyées une par une (batch 1), comme dans le scénario
interactif, puis toutes ensemble (recherche par batch) pour voir le débit.

Exemples :
  python -m rag.eval_retrieval --index flat --gpu-index
  python -m rag.eval_retrieval --index ivfpq --gpu-index --n-random 1000000
"""
import argparse
import json
import time

import numpy as np
import faiss
import torch

from rag.data import load_squad_rag
from rag.metrics import recall_at_k, reciprocal_rank
from rag.retriever import Retriever


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embed", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--index", default="flat", choices=["flat", "ivfpq"])
    p.add_argument("--gpu-index", action="store_true")
    p.add_argument("--fp32", action="store_true", help="modèle d'embedding en FP32")
    p.add_argument("--n-questions", type=int, default=1000)
    p.add_argument("--n-distractors", type=int, default=0)
    p.add_argument("--n-random", type=int, default=0,
                   help="vecteurs aléatoires ajoutés à l'index (étude du passage à l'échelle en taille)")
    p.add_argument("--out", default="results/retrieval.jsonl")
    args = p.parse_args()

    passages, queries = load_squad_rag(args.n_questions, args.n_distractors)
    retriever = Retriever(args.embed, fp16=not args.fp32,
                          index_type=args.index, gpu_index=args.gpu_index)

    t0 = time.perf_counter()
    retriever.build(passages, n_random=args.n_random)
    build_time = time.perf_counter() - t0

    embed_times, search_times = [], []
    hits = {1: [], 5: [], 10: []}
    rr = []
    for q in queries:
        torch.cuda.synchronize()
        t = time.perf_counter()
        emb = retriever.embed([q["question"]], is_query=True)
        torch.cuda.synchronize()
        embed_times.append(time.perf_counter() - t)

        t = time.perf_counter()
        ids = retriever.search(emb, k=10)[0].tolist()
        search_times.append(time.perf_counter() - t)

        for k in hits:
            hits[k].append(recall_at_k(ids, q["gold_pid"], k))
        rr.append(reciprocal_rank(ids, q["gold_pid"]))

    # Recherche par batch : toutes les questions en un appel (débit plutôt que latence)
    all_emb = retriever.embed([q["question"] for q in queries], is_query=True)
    retriever.search(all_emb[:10], k=10)  # échauffement
    t = time.perf_counter()
    retriever.search(all_emb, k=10)
    batch_search_s = time.perf_counter() - t

    ms = lambda values, pct: 1000 * float(np.percentile(values, pct))
    result = {
        "embed_model": args.embed, "index": args.index, "gpu_index": args.gpu_index,
        "fp16": not args.fp32, "n_passages": len(passages), "n_random": args.n_random,
        "index_size": retriever.index.ntotal, "n_queries": len(queries),
        "gpu": torch.cuda.get_device_name(0),
        "index_build_s": build_time,
        "recall@1": float(np.mean(hits[1])),
        "recall@5": float(np.mean(hits[5])),
        "recall@10": float(np.mean(hits[10])),
        "mrr@10": float(np.mean(rr)),
        "embed_p50_ms": ms(embed_times, 50), "embed_p95_ms": ms(embed_times, 95),
        "search_p50_ms": ms(search_times, 50), "search_p95_ms": ms(search_times, 95),
        "batch_search_qps": len(queries) / batch_search_s,
        "gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
        # threads CPU utilisables par FAISS (les résultats CPU en dépendent)
        "faiss_threads": faiss.omp_get_max_threads(),
    }
    print(json.dumps(result, indent=2))
    with open(args.out, "a") as f:  # une ligne JSON par exécution
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
