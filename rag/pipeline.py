"""End-to-end RAG baseline (batch 1) with the latency of each stage:

  question -> embedding -> vector search -> prefill (TTFT) -> decode (TPOT)

Also measures quality, to check later that optimisations do not degrade it:
  - recall@k: was the gold passage given to the LLM?
  - EM / F1:  is the generated answer correct?

Example:
  python -m rag.pipeline --top-k 3 --n-questions 200 --tag hf-bf16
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
    p = argparse.ArgumentParser()
    p.add_argument("--embed", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--gpu-index", action="store_true")
    p.add_argument("--top-k", type=int, default=3, help="passages given to the LLM")
    p.add_argument("--n-questions", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--warmup", type=int, default=5, help="first requests not measured")
    p.add_argument("--tag", default="hf-bf16", help="name of the variant in the results")
    p.add_argument("--out", default="results/pipeline.jsonl")
    args = p.parse_args()

    passages, queries = load_squad_rag(args.n_questions)
    retriever = Retriever(args.embed, gpu_index=args.gpu_index)
    retriever.build(passages)
    generator = HFGenerator(args.llm)

    rows = []
    for i, q in enumerate(queries):
        # 1. Embedding of the question
        torch.cuda.synchronize()
        t = time.perf_counter()
        emb = retriever.embed([q["question"]], is_query=True)
        torch.cuda.synchronize()
        embed_s = time.perf_counter() - t

        # 2. Vector search
        t = time.perf_counter()
        ids = retriever.search(emb, k=args.top_k)[0].tolist()
        search_s = time.perf_counter() - t

        # 3. + 4. Prefill and decode (timed inside the generator)
        prompt = generator.build_prompt(q["question"], [passages[j] for j in ids])
        gen = generator.generate(prompt, args.max_new_tokens)

        # The first requests include CUDA init / kernel selection: skip them
        if i < args.warmup:
            continue

        rows.append({
            "embed_s": embed_s,
            "search_s": search_s,
            "ttft_s": gen["ttft_s"],
            "tpot_s": gen["tpot_s"],
            "e2e_s": embed_s + search_s + gen["ttft_s"] + gen["decode_s"],
            "prompt_tokens": gen["prompt_tokens"],
            "hit": recall_at_k(ids, q["gold_pid"], args.top_k),
            "em": exact_match(gen["text"], q["answers"]),
            "f1": f1(gen["text"], q["answers"]),
        })

    result = {"tag": args.tag, "embed_model": args.embed, "llm": args.llm,
              "top_k": args.top_k, "n": len(rows), "gpu": torch.cuda.get_device_name(0)}

    # Latency distribution in ms (p50 / p95 / p99, not only the mean)
    for key in ["embed_s", "search_s", "ttft_s", "tpot_s", "e2e_s"]:
        values = [r[key] for r in rows]
        name = key[:-2]
        for pct in (50, 95, 99):
            result[f"{name}_p{pct}_ms"] = 1000 * float(np.percentile(values, pct))

    result["prompt_tokens_mean"] = float(np.mean([r["prompt_tokens"] for r in rows]))
    result[f"recall@{args.top_k}"] = float(np.mean([r["hit"] for r in rows]))
    result["em"] = 100 * float(np.mean([r["em"] for r in rows]))
    result["f1"] = 100 * float(np.mean([r["f1"] for r in rows]))
    result["gpu_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20

    print(json.dumps(result, indent=2))
    with open(args.out, "a") as f:  # one JSON line per run
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
