"""End-to-end RAG baseline, batch 1, with per-stage latency breakdown:
embedding -> vector search -> prefill (TTFT) -> decode (TPOT).

Example:
  python -m rag.pipeline --llm Qwen/Qwen2.5-7B-Instruct --top-k 3 --n-questions 200
"""
import argparse
import json
import time

import numpy as np
import torch

from rag.data import load_squad_rag
from rag.generator_hf import HFGenerator
from rag.metrics import exact_match, f1, recall_at_k
from rag.retriever import Retriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--gpu-index", action="store_true")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--n-questions", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="hf-bf16")
    ap.add_argument("--out", default="results/pipeline.jsonl")
    a = ap.parse_args()

    passages, queries = load_squad_rag(a.n_questions)
    ret = Retriever(a.embed, use_gpu_index=a.gpu_index)
    ret.build(passages)
    gen = HFGenerator(a.llm)
    torch.cuda.reset_peak_memory_stats()

    rows = []
    for i, q in enumerate(queries):
        torch.cuda.synchronize(); t = time.perf_counter()
        e = ret.embed([q["question"]], is_query=True)
        torch.cuda.synchronize(); t_embed = time.perf_counter() - t
        t = time.perf_counter()
        _, ids = ret.search(e, a.top_k)
        t_search = time.perf_counter() - t
        ctx_ids = ids[0].tolist()
        g = gen.generate(gen.build_prompt(q["question"], [passages[j] for j in ctx_ids]),
                         a.max_new_tokens)
        if i < a.warmup:
            continue
        rows.append({
            "embed_s": t_embed, "search_s": t_search,
            "ttft_s": g["ttft_s"], "tpot_s": g["tpot_s"],
            "e2e_s": t_embed + t_search + g["ttft_s"] + g["tpot_s"] * max(g["new_tokens"] - 1, 0),
            "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"],
            "hit": recall_at_k(ctx_ids, q["gold_pid"], a.top_k),
            "em": exact_match(g["text"], q["answers"]), "f1": f1(g["text"], q["answers"]),
        })

    def pct(key, scale=1e3):
        v = [r[key] for r in rows]
        return {f"{key}_p50": scale * float(np.percentile(v, 50)),
                f"{key}_p95": scale * float(np.percentile(v, 95)),
                f"{key}_p99": scale * float(np.percentile(v, 99))}

    res = {"tag": a.tag, "embed_model": a.embed, "llm": a.llm, "top_k": a.top_k,
           "n": len(rows), "gpu": torch.cuda.get_device_name(0)}
    for k in ["embed_s", "search_s", "ttft_s", "tpot_s", "e2e_s"]:
        res |= pct(k)
    res |= {
        "prompt_tokens_mean": float(np.mean([r["prompt_tokens"] for r in rows])),
        f"recall@{a.top_k}": float(np.mean([r["hit"] for r in rows])),
        "em": 100 * float(np.mean([r["em"] for r in rows])),
        "f1": 100 * float(np.mean([r["f1"] for r in rows])),
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
    }
    print(json.dumps(res, indent=2))
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
