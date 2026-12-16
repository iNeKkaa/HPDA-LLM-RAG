"""Tableau de synthèse orienté TTFT : ce que voit l'utilisateur avant le premier mot.

    python -m rag.ttft_table

TTFT perçu = embedding + recherche + reranker + TTFT du LLM (somme des médianes : une
approximation, les médianes ne s'additionnent pas exactement). La part du RAG montre le
coût fixe qu'aucune optimisation du LLM ne supprime (loi d'Amdahl). Speedup calculé sur le
bout en bout p50, par rapport à la baseline (Qwen2.5-7B dans transformers).
Lit results/pipeline*.jsonl ; pour un tag mesuré plusieurs fois, garde la dernière mesure.
"""
import glob
import json

BASELINE = "hf-7b-bf16"
# Variantes retenues, dans l'ordre du tableau : (tag, libellé)
ROWS = [
    ("hf-7b-bf16", "Baseline : Qwen2.5-7B, transformers"),
    ("vllm-7b-bf16", "Même 7B, vLLM"),
    ("vllm-7b-bf16-k5-prefix-off", "Même 7B, vLLM, 5 passages (k = 5)"),
    ("vllm-7b-int8", "Même 7B INT8 (GPTQ), vLLM"),
    ("vllm-7b-int4", "Même 7B INT4 (AWQ), vLLM"),
    ("vllm-dense9b-bf16", "Qwen3.5-9B, vLLM"),
    ("vllm-moe-int4", "MoE 35B-A3B INT4, vLLM (k = 3)"),
    ("vllm-moe-int4-k1-prefix-off", "MoE, 1 seul passage (k = 1)"),
    ("vllm-moe-int4-mtp3", "MoE + speculative decoding MTP (3)"),
    ("vllm-moe-int4-rerank20", "MoE + reranker bge, 20 candidats"),
    ("vllm-moe-int4-rerank20-minilm", "MoE + reranker MiniLM, 20 candidats"),
    ("vllm-moe-int4-rerank50-minilm", "MoE + reranker MiniLM, 50 candidats"),
    ("vllm-moe-int4-embed-large", "MoE + embedding bge-large"),
    ("vllm-moe-fp8-tp2", "MoE FP8 sur 2 GPU"),
    ("sglang-moe-int4", "MoE, SGLang"),
    ("llamacpp-moe-q4km-a100", "MoE Q4_K_M, llama.cpp"),
    ("llamacpp-qwen4-q4km-engram-ram", "Qwen4, llama.cpp, table en RAM"),
    ("vllm-dense27b-int4", "Qwen3.5-27B INT4, vLLM"),
    ("llamacpp-9b-q4km-t4", "Qwen3.5-9B Q4_K_M, llama.cpp, T4"),
]


def main():
    latest = {}
    for f in sorted(glob.glob("results/pipeline*.jsonl")):
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            latest[d["tag"]] = d
    base_e2e = latest[BASELINE]["e2e_p50_ms"]

    print("| Variante | TTFT perçu p50 | dont RAG | TTFT du LLM | Bout en bout p50 | Speedup | F1 |")
    print("|---|---|---|---|---|---|---|")
    for tag, label in ROWS:
        d = latest.get(tag)
        if d is None:
            continue
        rag = d["embed_p50_ms"] + d["search_p50_ms"] + d.get("rerank_p50_ms", 0)
        perceived = rag + d["ttft_p50_ms"]
        print(f"| {label} | {perceived:.0f} ms | {rag:.0f} ms ({100 * rag / perceived:.0f} %) "
              f"| {d['ttft_p50_ms']:.0f} ms | {d['e2e_p50_ms']:.0f} ms "
              f"| {base_e2e / d['e2e_p50_ms']:.2f}× | {d['f1']:.1f} |")


if __name__ == "__main__":
    main()
