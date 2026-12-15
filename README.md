# HPDA 2026 – LLM + RAG: GPU optimisation of a full RAG system

Projet PAH « Déploiement IA HPML » – CY Tech ING3, 2026–2027.

Authors: Antoine Metz (@iNeKkaa)

## Goal

Study and optimise the GPU side of a Retrieval-Augmented Generation system
(embedding → vector search → optional reranker → LLM generation), not build
an application.

## Target scenario (to be refined)

Interactive document QA assistant serving several concurrent users.

| Metric | Why | Target |
|---|---|---|
| TTFT p95 | perceived responsiveness, prefill-bound | < 1 s |
| TPOT p95 | reading speed, decode / bandwidth-bound | < 50 ms |
| End-to-end latency p50/p95/p99 | full request incl. retrieval | – |
| Throughput (req/s, tok/s) vs concurrency | serving capacity | 1, 8, 32 users |
| GPU memory (weights, KV cache, index) | everything shares one GPU | ≤ 40 GB (A100) |
| Recall@k, MRR | retrieval quality must not degrade | – |
| EM / F1 | answer quality must not degrade | – |

## Evaluation set

SQuAD v1.1: the unique validation contexts form the corpus (optionally grown
with train contexts as distractors), questions provide both the gold passage
(retrieval ground truth) and gold answers (EM/F1). Same fixed set for every
variant.

## Experiment plan

| Stage | Variants |
|---|---|
| Embedding | bge-small vs bge-base, FP32 / FP16 / INT8 (ONNX Runtime) |
| Vector search | FAISS CPU vs FAISS GPU, Flat vs IVF-PQ, cuVS CAGRA |
| Reranker | none vs bge-reranker-base |
| LLM | Qwen2.5-7B-Instruct BF16 vs AWQ/GPTQ INT4 vs W8A8 INT8 |
| Serving engine | HF transformers (baseline), vLLM, SGLang, llama.cpp |
| Engine mechanisms | continuous batching, paged KV cache, prefix caching |
| Hardware | A100-PCIE-40GB (FT3) vs a second architecture |
| Profiling | Nsight Systems, PyTorch Profiler, roofline analysis |

Note: Ampere (A100) has INT8/BF16 Tensor Cores but no native FP8 (Ada/Hopper+).

## Layout

```text
rag/
├── data.py           SQuAD-based corpus + queries with ground truth
├── retriever.py      embedding model + FAISS index (CPU/GPU)
├── generator_hf.py   HF baseline generator, exact TTFT / TPOT
├── metrics.py        EM, F1, Recall@k, MRR
├── timing.py         CUDA-synchronised timers
├── eval_retrieval.py retrieval quality + latency benchmark
└── pipeline.py       end-to-end baseline with per-stage breakdown
slurm/                FT3 setup and job scripts
results/              raw JSONL/CSV results
report/               report sources
```

## Running on FT3

```bash
./slurm/setup_env.sh          # once
sbatch slurm/baseline.slurm
```
