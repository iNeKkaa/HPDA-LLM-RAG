"""Résume une trace du profileur PyTorch (vLLM) : temps GPU par famille de noyaux.

    python -m rag.kernels <dossier_de_traces> --tag vllm-moe-int4 --phase prefill

Lit les fichiers *.json(.gz) du dossier (une trace par processus), additionne la durée des
noyaux CUDA par famille (attention, MoE, multiplications de matrices...), affiche le
tableau et l'ajoute à results/profiling/kernels.jsonl.
"""
import argparse
import collections
import glob
import gzip
import json
import os
import re

# Famille d'un noyau d'après son nom (premier motif qui correspond).
# merge_16x16..., recompute_w_u... : noyaux Triton de l'attention linéaire (Gated DeltaNet).
FAMILIES = [
    ("MoE (experts, routage)", r"moe|expert|marlin_moe|topk|router|align_block"),
    ("attention linéaire", r"gated_delta|chunk_|fla_|recurrent|causal_conv|conv1d|ssm|mamba"
                           r"|merge_16x16|recompute_w_u|solve_tril|wy_fast|kkt"),
    ("attention complète", r"flash|attn|attention|paged|fmha|softmax"),
    ("GEMM / GEMV (couches denses)", r"gemm|gemv|cutlass|sm80_|ampere_|marlin|cublas|xmma|matmul"),
    ("normalisation, activation", r"norm|rsqrt|silu|gelu|act_and_mul|swiglu|sigmoid|rotary|rope"),
    ("copies, échantillonnage, autres", r"."),
]


def family(name):
    low = name.lower()
    for fam, pat in FAMILIES:
        if re.search(pat, low):
            return fam


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace_dir")
    p.add_argument("--tag", required=True)
    p.add_argument("--phase", required=True)
    p.add_argument("--out", default="results/profiling/kernels.jsonl")
    args = p.parse_args()

    total = collections.Counter()   # µs par famille
    top = collections.Counter()     # µs par noyau
    for f in glob.glob(os.path.join(args.trace_dir, "**", "*.json*"), recursive=True):
        opener = gzip.open if f.endswith(".gz") else open
        with opener(f, "rt") as fh:
            events = json.load(fh).get("traceEvents", [])
        for e in events:
            if e.get("cat") == "kernel" and "dur" in e:
                total[family(e["name"])] += e["dur"]
                top[e["name"][:90]] += e["dur"]

    gpu_ms = sum(total.values()) / 1000
    print(f"{args.tag} / {args.phase} : {gpu_ms:.1f} ms de noyaux GPU")
    for fam, us in total.most_common():
        print(f"  {fam:35s} {us / 1000:8.1f} ms  {100 * us / max(sum(total.values()), 1):5.1f} %")
    print("  noyaux les plus longs :")
    for name, us in top.most_common(5):
        print(f"    {us / 1000:8.1f} ms  {name}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a") as fh:
        fh.write(json.dumps({"tag": args.tag, "phase": args.phase, "gpu_ms": gpu_ms,
                             "families_ms": {k: v / 1000 for k, v in total.items()},
                             "top_kernels_ms": {k: v / 1000 for k, v in top.most_common(15)}}) + "\n")


if __name__ == "__main__":
    main()
