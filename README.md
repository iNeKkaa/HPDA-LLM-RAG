# HPDA 2026 – LLM + RAG: GPU optimisation of a full RAG system

Projet PAH « Déploiement IA HPML » – CY Tech ING3, 2026–2027.

Authors: Antoine Metz (@iNeKkaa)
Nathan Poireault (@poireaultn)
Thierry Berard (@ThryB64)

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
| LLM (main) | Qwen3.5-35B-A3B (MoE, ~3B active): GPTQ-Int4 on 1 A100, FP8 on 2 A100 (TP=2) |
| LLM (dense references) | Qwen3.5-9B BF16, Qwen3.5-27B GPTQ-Int4 (same generation); Qwen2.5-7B for the engine effect |
| Serving engine | HF transformers (baseline), vLLM, SGLang, llama.cpp |
| Engine mechanisms | continuous batching, paged KV cache, prefix caching |
| Hardware | A100-PCIE-40GB (FT3) vs a second architecture |
| Profiling | Nsight Systems, PyTorch Profiler, roofline analysis |

## Model choice

- **Main: `Qwen/Qwen3.5-35B-A3B`**, a Mixture-of-Experts (256 experts, 8 active
  per token, ~3B active parameters). Memory-wise it is a 35B model (72 GB in
  BF16, does not fit one A100-40GB), but each decoded token only reads the
  active experts, like a ~3B model. With batching, different tokens use
  different experts, so more weights are read: good case for the
  compute-vs-memory analysis. Only 10 of its 40 layers use full attention
  (the others are linear attention), so the KV cache is small.
- **Dense references, same generation: `Qwen/Qwen3.5-9B`** (similar size to a
  7B, BF16 on 1 GPU) and **`Qwen/Qwen3.5-27B-GPTQ-Int4`** (only the MLP layers
  are INT4, attention stays BF16: 26.6 GiB on the GPU, more than the MoE INT4;
  needs `--language-model-only --max-num-seqs 64` to fit on a 40 GB A100). Same family and tokenizer as the MoE, so a quality or
  speed gap comes from the architecture (dense vs MoE), not from a newer model.
- **`Qwen/Qwen2.5-7B-Instruct`**: naive HF baseline, and the same model in
  transformers vs vLLM isolates the effect of the serving engine.
- Official quantized checkpoints exist (GPTQ-Int4, FP8), Apache 2.0, no gated access.

## Hardware / software constraints

- FT3: NVIDIA A100-PCIE-40GB only (Ampere). INT8/BF16 Tensor Cores, **no native FP8**:
  vLLM runs FP8 checkpoints as weight-only FP8 (W8A16) on Ampere.
- Driver 570 = CUDA <= 12.8, so vLLM is pinned to 0.19.1 (last CUDA 12.8 build).

## Layout

```text
rag/
├── data.py           SQuAD-based corpus + queries with ground truth
├── retriever.py      embedding model + FAISS index (CPU/GPU)
├── generator_hf.py   HF baseline generator, exact TTFT / TPOT
├── metrics.py        EM, F1, Recall@k, MRR
├── eval_retrieval.py retrieval quality + latency benchmark
└── pipeline.py       end-to-end baseline with per-stage breakdown
slurm/                FT3 setup and job scripts
results/              raw JSONL/CSV results
report/               report sources
```

## Running on FT3

```bash
./slurm/setup_env.sh                                   # once
sbatch slurm/baseline.slurm                            # retrieval + HF baseline
sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=vllm-moe-int4 slurm/vllm.slurm
```
