"""Génère les figures du rapport dans docs/figures/ à partir des résultats bruts.

    python -m rag.figures

Lit uniquement results/ et rag/ttft_table.py, sans rien modifier.
"""
import glob
import json
import os
import re
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rag.ttft_table import ROWS

OUT_DIR = "docs/figures"

# Couleurs fixes par moteur / modèle / étape sur toutes les figures
COULEURS = {
    "vllm_moe": "#1f77b4",      # bleu : Qwen3.5-35B-A3B INT4 sur vLLM
    "sglang_moe": "#ff7f0e",    # orange : MoE sur SGLang
    "llamacpp_moe": "#2ca02c",  # vert : MoE sur llama.cpp
    "vllm_7b": "#7f7f7f",       # gris : Qwen2.5-7B BF16 sur vLLM
    "a100": "#1f77b4",          # bleu : NVIDIA A100-PCIE-40GB
    "t4": "#d62728",            # rouge : NVIDIA T4
    "embed": "#4c78a8",
    "search": "#72b7b2",
    "rerank": "#f58518",
    "llm_ttft": "#e45756",
}


def charger_pipeline():
    """Lit results/pipeline*.jsonl ; garde la dernière mesure pour chaque tag."""
    latest = {}
    for path in sorted(glob.glob("results/pipeline*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    latest[d["tag"]] = d
    return latest


def charger_bench():
    """Lit results/bench/*_c*_r*.json et renvoie la médiane de output_throughput."""
    runs = defaultdict(lambda: defaultdict(list))
    for path in glob.glob("results/bench/*_c*_r*.json"):
        m = re.match(r"(.+)_c(\d+)_r\d+\.json$", os.path.basename(path))
        if m:
            with open(path, encoding="utf-8") as f:
                runs[m.group(1)][int(m.group(2))].append(json.load(f))
    medians = {}
    for tag, by_users in runs.items():
        medians[tag] = {
            u: statistics.median(r["output_throughput"] for r in rs)
            for u, rs in sorted(by_users.items())
        }
    return medians


def fig_debit_charge(bench):
    """Figure 1 : débit (tokens/s) selon la concurrence (1 à 64 utilisateurs)."""
    courbes = [
        ("vllm-moe-int4", "MoE 35B-A3B INT4 · vLLM", COULEURS["vllm_moe"], "o"),
        ("sglang-moe-int4", "MoE 35B-A3B INT4 · SGLang", COULEURS["sglang_moe"], "s"),
        ("llamacpp-moe-q4km-a100", "MoE 35B-A3B Q4_K_M · llama.cpp", COULEURS["llamacpp_moe"], "^"),
        ("vllm-7b-bf16", "Qwen2.5-7B BF16 · vLLM", COULEURS["vllm_7b"], "D"),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for tag, label, color, marker in courbes:
        if tag not in bench:
            continue
        xs = sorted(bench[tag])
        ys = [bench[tag][x] for x in xs]
        ax.plot(range(len(xs)), ys, marker=marker, linewidth=2, color=color, label=label)
        ax.annotate(f"{ys[-1]:.0f}", (len(xs) - 1, ys[-1]),
                    textcoords="offset points", xytext=(6, 0), va="center",
                    fontsize=8, color=color, fontweight="bold")

    paliers = [1, 4, 16, 32, 64]
    ax.set_xticks(range(len(paliers)))
    ax.set_xticklabels([str(u) for u in paliers])
    ax.set_xlim(-0.2, len(paliers) - 0.55)
    ax.set_xlabel("Utilisateurs simultanés")
    ax.set_ylabel("Débit de génération (tokens/s)")
    ax.set_title("Montée en charge sur A100 : débit selon le moteur (médiane de 3 runs)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)
    fig.savefig(os.path.join(OUT_DIR, "debit_charge.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_ttft_percu(pipeline):
    """Figure 2 : TTFT perçu p50 décomposé par étape pour les variantes de ttft_table.py."""
    items = [(tag, label, pipeline[tag]) for tag, label in ROWS if tag in pipeline]
    items.reverse()  # baseline en haut du graphique

    labels = [label for _, label, _ in items]
    embed = [d["embed_p50_ms"] for _, _, d in items]
    search = [d["search_p50_ms"] for _, _, d in items]
    rerank = [d.get("rerank_p50_ms", 0.0) for _, _, d in items]
    llm = [d["ttft_p50_ms"] for _, _, d in items]
    f1s = [d["f1"] for _, _, d in items]

    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    ys = range(len(items))
    b_search = embed
    b_rerank = [e + s for e, s in zip(embed, search)]
    b_llm = [r + rr for r, rr in zip(b_rerank, rerank)]

    ax.barh(ys, embed, color=COULEURS["embed"], label="Embedding (ms)")
    ax.barh(ys, search, left=b_search, color=COULEURS["search"], label="Recherche FAISS (ms)")
    ax.barh(ys, rerank, left=b_rerank, color=COULEURS["rerank"], label="Reranker (ms)")
    ax.barh(ys, llm, left=b_llm, color=COULEURS["llm_ttft"], label="Prefill LLM / TTFT (ms)")

    totaux = [b + l for b, l in zip(b_llm, llm)]
    for y, tot, f1_val in zip(ys, totaux, f1s):
        ax.text(tot + 3, y, f"{tot:.0f} ms (F1 {f1_val:.1f})", va="center", fontsize=8.5)

    ax.set_yticks(list(ys))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, max(totaux) * 1.24)
    ax.set_xlabel("TTFT perçu p50 (ms)")
    ax.set_title("Décomposition du TTFT perçu avant le premier mot (A100 / T4, 1 utilisateur)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    fig.savefig(os.path.join(OUT_DIR, "ttft_percu.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_topk_compromis(pipeline):
    """Figure 3 : compromis top-k (k = 1, 3, 5, 10) sur la qualité (F1) et le TTFT."""
    ks = [1, 3, 5, 10]
    series = [
        ("vllm-moe-int4", "MoE 35B-A3B INT4 · vLLM", COULEURS["vllm_moe"], "o"),
        ("vllm-7b-bf16", "Qwen2.5-7B BF16 · vLLM", COULEURS["vllm_7b"], "D"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2))

    for prefix, label, color, marker in series:
        k_vals, f1_vals, ttft_vals = [], [], []
        for k in ks:
            tag = f"{prefix}-k{k}-prefix-off"
            if tag in pipeline:
                d = pipeline[tag]
                k_vals.append(k)
                f1_vals.append(d["f1"])
                ttft_vals.append(d["embed_p50_ms"] + d["search_p50_ms"] + d["ttft_p50_ms"])
        ax1.plot(k_vals, ttft_vals, marker=marker, linewidth=2, color=color, label=label)
        ax2.plot(k_vals, f1_vals, marker=marker, linewidth=2, color=color, label=label)
        for k, t, f1_v in zip(k_vals, ttft_vals, f1_vals):
            ax1.annotate(f"{t:.0f}", (k, t), textcoords="offset points", xytext=(0, 6),
                         ha="center", fontsize=8, color=color)
            ax2.annotate(f"{f1_v:.1f}", (k, f1_v), textcoords="offset points", xytext=(0, 6),
                         ha="center", fontsize=8, color=color)

    for ax in (ax1, ax2):
        ax.set_xticks(ks)
        ax.set_xlabel("Nombre de passages fournis au LLM (top-k)")
        ax.grid(True, linestyle="--", alpha=0.4)

    ax1.set_ylabel("TTFT perçu p50 (ms)")
    ax1.set_title("Latence avant le premier mot")
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.15)
    ax1.legend(frameon=True, fontsize=8.5)

    ax2.set_ylabel("Score F1 (%)")
    ax2.set_title("Qualité de réponse (SQuAD)")
    ax2.set_ylim(60, 84)
    ax2.legend(frameon=True, fontsize=8.5)

    fig.suptitle("Compromis nombre de passages (top-k) : qualité contre TTFT (cache désactivé)",
                 fontsize=11, y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "topk_compromis.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_t4_vs_a100(pipeline):
    """Figure 4 : comparaison A100 contre T4 sur Qwen3.5-9B (Q4_K_M et Q8_0, llama.cpp)."""
    quants = [("q4km", "Q4_K_M"), ("q80", "Q8_0")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    xs = [0, 1]
    w = 0.34

    for ax, cle, titre, ylabel in [
        (ax1, "tpot_p50_ms", "Décodage (limité par la bande passante)", "TPOT p50 (ms/token)"),
        (ax2, "ttft_p50_ms", "Prefill (limité par le calcul)", "TTFT LLM p50 (ms)"),
    ]:
        vals_a100 = [pipeline[f"llamacpp-9b-{q}-a100"][cle] for q, _ in quants]
        vals_t4 = [pipeline[f"llamacpp-9b-{q}-t4"][cle] for q, _ in quants]

        b1 = ax.bar([x - w / 2 for x in xs], vals_a100, width=w, color=COULEURS["a100"], label="A100-PCIE-40GB")
        b2 = ax.bar([x + w / 2 for x in xs], vals_t4, width=w, color=COULEURS["t4"], label="Tesla T4")

        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)
        for bar, v_a in zip(b2, vals_a100):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.1f}\n({h / v_a:.1f}×)",
                    ha="center", va="bottom", fontsize=8.5)

        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in quants])
        ax.set_xlabel("Quantification de Qwen3.5-9B (llama.cpp)")
        ax.set_ylabel(ylabel)
        ax.set_title(titre)
        ax.set_ylim(0, max(vals_t4) * 1.28)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.suptitle("Changement d'architecture GPU : A100 (Ampere) contre T4 (Turing)",
                 fontsize=11, y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "t4_vs_a100.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pipeline = charger_pipeline()
    bench = charger_bench()

    fig_debit_charge(bench)
    fig_ttft_percu(pipeline)
    fig_topk_compromis(pipeline)
    fig_t4_vs_a100(pipeline)

    for fname in sorted(os.listdir(OUT_DIR)):
        if fname.endswith(".png"):
            print("Généré :", os.path.join(OUT_DIR, fname))


if __name__ == "__main__":
    main()
