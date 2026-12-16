"""Benchmark RAG de bout en bout (batch 1) avec la latence de chaque étape :

  question -> embedding -> recherche vectorielle -> prefill (TTFT) -> decode (TPOT)

Mesure aussi la qualité, pour vérifier ensuite que les optimisations ne la dégradent pas :
  - recall@k : le passage de référence a-t-il été donné au LLM ?
  - EM / F1 :  la réponse générée est-elle correcte ?

Deux backends pour le LLM :
  hf   Hugging Face transformers seul dans ce processus (référence naïve)
  api  un serveur compatible OpenAI déjà lancé (vLLM, SGLang, llama.cpp)

Exemples :
  python -m rag.pipeline --backend hf --llm Qwen/Qwen2.5-7B-Instruct --tag hf-7b-bf16
  python -m rag.pipeline --backend api --llm Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 --tag vllm-moe-int4
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from rag.data import load_squad_rag
from rag.metrics import exact_match, f1, recall_at_k
from rag.prompt import build_messages
from rag.retriever import Retriever


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embed", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--backend", default="hf", choices=["hf", "api"])
    p.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--api-url", default="http://localhost:8000/v1")
    p.add_argument("--gpu-index", action="store_true")
    p.add_argument("--top-k", type=int, default=3, help="passages donnés au LLM")
    p.add_argument("--n-questions", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--warmup", type=int, default=5, help="premières requêtes non mesurées")
    p.add_argument("--tag", default="hf-bf16", help="nom de la variante dans les résultats")
    p.add_argument("--out", default="results/pipeline.jsonl")
    p.add_argument("--rerank-candidates", type=int, default=0,
                   help="0 = sans reranker ; N = FAISS ramène N passages, le reranker garde les top-k")
    p.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    args = p.parse_args()

    passages, queries = load_squad_rag(args.n_questions)
    retriever = Retriever(args.embed, gpu_index=args.gpu_index)
    retriever.build(passages)
    reranker = None
    if args.rerank_candidates:
        from rag.reranker import Reranker
        reranker = Reranker(args.reranker)
    if args.backend == "hf":
        from rag.generator_hf import HFGenerator
        generator = HFGenerator(args.llm)
    else:
        from rag.generator_api import APIGenerator
        generator = APIGenerator(args.llm, args.api_url)

    rows = []
    for i, q in enumerate(queries):
        # 1. Embedding de la question
        torch.cuda.synchronize()
        t = time.perf_counter()
        emb = retriever.embed([q["question"]], is_query=True)
        torch.cuda.synchronize()
        embed_s = time.perf_counter() - t

        # 2. Recherche vectorielle
        t = time.perf_counter()
        n_search = args.rerank_candidates or args.top_k
        ids = retriever.search(emb, k=n_search)[0].tolist()
        search_s = time.perf_counter() - t

        # 2 bis. Reranker (optionnel) : garde les top-k parmi les N candidats
        rerank_s = 0.0
        if reranker:
            torch.cuda.synchronize()
            t = time.perf_counter()
            ids = reranker.rerank(q["question"], passages, ids, args.top_k)
            torch.cuda.synchronize()
            rerank_s = time.perf_counter() - t

        # 3. + 4. Prefill et decode (chronométrés dans le générateur)
        contexts = [passages[j] for j in ids]
        if args.backend == "hf":
            gen = generator.generate(generator.build_prompt(q["question"], contexts),
                                     args.max_new_tokens)
        else:
            gen = generator.generate(build_messages(q["question"], contexts),
                                     args.max_new_tokens)

        # Les premières requêtes incluent l'init CUDA / le choix des kernels : on les ignore
        if i < args.warmup:
            continue

        rows.append({
            "embed_s": embed_s,
            "search_s": search_s,
            "rerank_s": rerank_s,
            "ttft_s": gen["ttft_s"],
            "tpot_s": gen["tpot_s"],
            "e2e_s": embed_s + search_s + rerank_s + gen["ttft_s"] + gen["decode_s"],
            "prompt_tokens": gen["prompt_tokens"],
            "hit": recall_at_k(ids, q["gold_pid"], args.top_k),
            "em": exact_match(gen["text"], q["answers"]),
            "f1": f1(gen["text"], q["answers"]),
            # conservés pour inspecter les réponses (non utilisés dans le résumé)
            "question": q["question"], "answer": gen["text"], "gold": q["answers"],
            "new_tokens": gen["new_tokens"],
        })

    result = {"tag": args.tag, "backend": args.backend, "embed_model": args.embed, "llm": args.llm,
              "top_k": args.top_k, "rerank_candidates": args.rerank_candidates, "n": len(rows), "gpu": torch.cuda.get_device_name(0)}

    # Distribution des latences en ms (p50 / p95 / p99, pas seulement la moyenne)
    for key in ["embed_s", "search_s", "rerank_s", "ttft_s", "tpot_s", "e2e_s"]:
        values = [r[key] for r in rows]
        name = key[:-2]
        for pct in (50, 95, 99):
            result[f"{name}_p{pct}_ms"] = 1000 * float(np.percentile(values, pct))

    result["prompt_tokens_mean"] = float(np.mean([r["prompt_tokens"] for r in rows]))
    result[f"recall@{args.top_k}"] = float(np.mean([r["hit"] for r in rows]))
    result["em"] = 100 * float(np.mean([r["em"] for r in rows]))
    result["f1"] = 100 * float(np.mean([r["f1"] for r in rows]))
    # Mémoire de ce processus seulement (modèle d'embedding + FAISS, + LLM pour le backend hf).
    # Avec le backend api, la mémoire du serveur est relevée avec nvidia-smi dans le job.
    result["gpu_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20

    result["new_tokens_mean"] = float(np.mean([r["new_tokens"] for r in rows]))

    # Toutes les réponses de l'exécution, pour vérifier ce que le modèle écrit vraiment
    os.makedirs("results/answers", exist_ok=True)
    with open(f"results/answers/{args.tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("question", "answer", "gold", "em", "f1")}) + "\n")

    print(json.dumps(result, indent=2))
    with open(args.out, "a") as f:  # une ligne JSON par exécution
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
