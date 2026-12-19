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


def charger_jsonl(path):
    """Lit un fichier JSONL ; garde la dernière mesure pour chaque tag."""
    latest = {}
    if not os.path.exists(path):
        return latest
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                latest[d["tag"]] = d
    return latest


def charger_pipeline():
    """Lit results/pipeline*.jsonl ; garde la dernière mesure pour chaque tag."""
    latest = {}
    for path in sorted(glob.glob("results/pipeline*.jsonl")):
        latest.update(charger_jsonl(path))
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


def charger_bench_complet():
    """Lit results/bench/*_c*_r*.json et renvoie médiane de débit et TPOT par palier."""
    runs = defaultdict(lambda: defaultdict(list))
    for path in glob.glob("results/bench/*_c*_r*.json"):
        m = re.match(r"(.+)_c(\d+)_r\d+\.json$", os.path.basename(path))
        if m:
            with open(path, encoding="utf-8") as f:
                runs[m.group(1)][int(m.group(2))].append(json.load(f))
    medians = {}
    for tag, by_users in runs.items():
        medians[tag] = {
            u: {
                "thr": statistics.median(r["output_throughput"] for r in rs),
                "tpot": statistics.median(r["median_tpot_ms"] for r in rs),
            }
            for u, rs in sorted(by_users.items())
        }
    return medians


def ttft_percu(d):
    """Temps total perçu avant le premier token : embedding + recherche + rerank + LLM."""
    return (
        d["embed_p50_ms"]
        + d["search_p50_ms"]
        + d.get("rerank_p50_ms", 0.0)
        + d["ttft_p50_ms"]
    )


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


def fig_phase2_pareto(configs_q35):
    """Figure 5 : front de Pareto TTFT perçu vs F1 pour Qwen3.5-35B-A3B (Phase 2)."""
    if not configs_q35 or "vllm-moe-int4-ref" not in configs_q35:
        return
    f1_ref = configs_q35["vllm-moe-int4-ref"]["f1"]
    garde_fou = f1_ref - 3.0

    styles = {
        "vllm-moe-int4-ref": ("#64748b", "s", (8, 6), False, True),
        "vllm-moe-int4-k1": ("#dc2626", "x", (-18, 5), False, False),
        "vllm-moe-int4-large-k1": ("#dc2626", "x", (6, -4), False, False),
        "vllm-moe-int4-k2": ("#2563eb", "o", (-12, 8), False, True),
        "vllm-moe-int4-large-k2": ("#2563eb", "o", (-58, -6), True, True),
        "vllm-moe-int4-rr5-k2": ("#059669", "D", (-48, -22), True, False),
        "vllm-moe-int4-rr5-k1": ("#059669", "D", (-52, 10), True, True),
        "vllm-moe-int4-rr10-k1": ("#059669", "D", (-32, 22), True, False),
        "vllm-moe-int4-rr20-k1": ("#059669", "D", (-36, -24), True, False),
        "vllm-moe-int4-large-rr5-k1": ("#d97706", "P", (-68, 12), True, True),
        "vllm-moe-int4-rr10-k1-mtp1": ("#7c3aed", "^", (-14, -36), True, False),
        "vllm-moe-int4-rr5-k1-mtp3": ("#7c3aed", "^", (18, -26), True, False),
        "vllm-moe-int4-rr10-k1-mtp3": ("#7c3aed", "^", (-16, 30), True, True),
        "vllm-moe-int4-large-rr20-k1": ("#d97706", "P", (44, 10), True, False),
        "vllm-moe-int4-rr10-k1-mtp5": ("#7c3aed", "^", (32, -13), True, False),
        "vllm-moe-int4-rr20-k1-mtp3": ("#7c3aed", "^", (28, 1), True, False),
        "vllm-moe-int4-batched8192": ("#94a3b8", "o", (-28, -16), False, False),
        "vllm-moe-int4-k2-mtp1": ("#64748b", "o", (-26, -15), False, False),
        "vllm-moe-int4-large": ("#d97706", "P", (-16, 8), False, True),
        "vllm-moe-int4-mtp3": ("#7c3aed", "^", (-14, 8), False, False),
        "vllm-moe-int4-k2-mtp3": ("#64748b", "o", (8, -6), False, False),
    }

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.axhspan(64, garde_fou, color="#fee2e2", alpha=0.45,
               label=f"Zone hors garde-fou (F1 < {garde_fou:.1f})")
    ax.axhline(garde_fou, color="#dc2626", linestyle="--", linewidth=1.3,
               label=f"Garde-fou qualité (réf − 3 = {garde_fou:.1f})")

    for tag, (col, mk, offset, leader, bold) in styles.items():
        if tag not in configs_q35:
            continue
        d = configs_q35[tag]
        x, y = ttft_percu(d), d["f1"]
        sz = 75 if bold else 45
        kw = {"edgecolors": "white", "linewidths": 0.8} if mk != "x" else {"linewidths": 1.7}
        ax.scatter(x, y, color=col, marker=mk, s=sz, zorder=4, **kw)
        label = tag.replace("vllm-moe-int4-", "")
        arrow = dict(arrowstyle="-", color="#94a3b8", lw=0.6) if leader else None
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                    fontsize=7.8, fontweight="bold" if bold else "normal",
                    color="#1e293b", arrowprops=arrow)

    ax.set_xlabel("TTFT perçu p50 (ms)  —  plus bas = plus réactif")
    ax.set_ylabel("Score F1 (%)  —  plus haut = meilleur")
    ax.set_title("Phase 2 : exploration Qwen3.5-35B-A3B INT4 (1 utilisateur, A100)")
    ax.set_xlim(60, 131)
    ax.set_ylim(65.5, 86.2)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)
    fig.savefig(os.path.join(OUT_DIR, "phase2_pareto_qwen35.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_phase2_charge(bench_full):
    """Figure 6 : tenue en charge 1 → 64 utilisateurs des configs finales (Qwen3.5 vs Qwen4)."""
    courbes = [
        ("vllm-moe-int4-cfg-mid", "Qwen3.5 cfg-mid (rr5-k1, 250 tok)", "#059669", "D", "-"),
        ("vllm-moe-int4-cfg-ttft", "Qwen3.5 cfg-ttft (k=2, 400 tok)", "#2563eb", "o", "-"),
        ("vllm-moe-int4", "Qwen3.5 réf (k=3, 700 tok)", "#64748b", "s", "--"),
        ("vllm-moe-int4-cfg-tpot", "Qwen3.5 cfg-tpot (rr10-k1-mtp3)", "#7c3aed", "^", "-"),
        ("llamacpp-qwen4-cfg-ttft", "Qwen4 cfg-ttft (llama.cpp, 300 tok)", "#dc2626", "v", ":"),
    ]
    paliers = [1, 4, 16, 32, 64]
    xs = list(range(len(paliers)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    trouve = False
    for tag, label, col, mk, ls in courbes:
        if tag not in bench_full:
            continue
        trouve = True
        ys_thr = [bench_full[tag][u]["thr"] for u in paliers if u in bench_full[tag]]
        ys_tpot = [bench_full[tag][u]["tpot"] for u in paliers if u in bench_full[tag]]
        ax1.plot(xs[:len(ys_thr)], ys_thr, label=label, color=col, marker=mk, linestyle=ls, linewidth=2)
        ax2.plot(xs[:len(ys_tpot)], ys_tpot, label=label, color=col, marker=mk, linestyle=ls, linewidth=2)
        ax1.annotate(f"{ys_thr[-1]:.0f}", (len(ys_thr) - 1, ys_thr[-1]),
                     xytext=(5, 0), textcoords="offset points", va="center",
                     fontsize=8, fontweight="bold", color=col)

    if not trouve:
        plt.close(fig)
        return

    ax1.set_title("Débit de génération sous charge")
    ax1.set_ylabel("Débit (tokens/s)")
    ax1.set_xlim(-0.2, 4.55)
    ax1.set_ylim(0, 1700)

    ax2.axhline(50, color="#dc2626", linestyle="--", linewidth=1.2, label="Cible TPOT (< 50 ms)")
    ax2.set_title("Fluidité de décodage (TPOT p50)")
    ax2.set_ylabel("TPOT p50 (ms/token)")
    ax2.set_xlim(-0.2, 4.25)
    ax2.set_ylim(0, 195)

    for ax in (ax1, ax2):
        ax.set_xticks(xs)
        ax.set_xticklabels([str(u) for u in paliers])
        ax.set_xlabel("Utilisateurs simultanés")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    fig.suptitle("Phase 2 : montée en charge des configurations retenues (médiane de 3 runs sur A100)",
                 fontsize=11, y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "phase2_charge_configs.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_phase2_formats(quants_q35):
    """Figure 7 : comparaison des formats de poids sur les 3 configs finales de Qwen3.5."""
    if not quants_q35:
        return
    formats = [
        ("q35-gptq-int4", "GPTQ-Int4\n(1×A100)"),
        ("q35-awq-int4", "AWQ-Int4\n(1×A100)"),
        ("q35-fp8-tp2", "FP8 W8A16\n(2×A100)"),
        ("q35-bf16-tp2", "BF16 pur\n(2×A100)"),
    ]
    xs = list(range(len(formats)))
    ttft_k2 = [ttft_percu(quants_q35[f"{p}-k2"]) for p, _ in formats if f"{p}-k2" in quants_q35]
    ttft_rr5 = [ttft_percu(quants_q35[f"{p}-rr5-k1"]) for p, _ in formats if f"{p}-rr5-k1" in quants_q35]
    if len(ttft_k2) != len(formats) or len(ttft_rr5) != len(formats):
        return

    f1_k2 = [quants_q35[f"{p}-k2"]["f1"] for p, _ in formats]
    f1_rr5 = [quants_q35[f"{p}-rr5-k1"]["f1"] for p, _ in formats]
    f1_large = [
        quants_q35[f"{p}-large-rr5-k1"]["f1"] if f"{p}-large-rr5-k1" in quants_q35 else 0.0
        for p, _ in formats
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    w = 0.34
    b1 = ax1.bar([x - w / 2 for x in xs], ttft_k2, width=w, color="#2563eb", label="k2 (sans reranker)")
    b2 = ax1.bar([x + w / 2 for x in xs], ttft_rr5, width=w, color="#059669", label="rr5-k1 (MiniLM 5→1)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_ylabel("TTFT perçu p50 (ms)")
    ax1.set_title("Réactivité (TTFT perçu) selon le format")
    ax1.set_ylim(0, 165)
    ax1.legend(loc="upper left", fontsize=8, frameon=True)

    w3 = 0.25
    c1 = ax2.bar([x - w3 for x in xs], f1_k2, width=w3, color="#2563eb", label="k2")
    c2 = ax2.bar(xs, f1_rr5, width=w3, color="#059669", label="rr5-k1")
    c3 = ax2.bar([x + w3 for x in xs], f1_large, width=w3, color="#d97706", label="large-rr5-k1")
    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for idx, val in enumerate(f1_large):
        if val == 0.0:
            ax2.text(idx + w3, 71.0, "OOM", ha="center", va="bottom",
                     fontsize=7.6, fontweight="bold", color="#b91c1c")
    ax2.set_ylabel("Score F1 (%)")
    ax2.set_title("Qualité SQuAD (F1) selon le format")
    ax2.set_ylim(70, 86.2)
    ax2.legend(loc="upper right", ncol=3, fontsize=7.6, frameon=True)

    for ax in (ax1, ax2):
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in formats], fontsize=8.4)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Phase 2 (étape 5) : formats de poids sur Qwen3.5-35B-A3B (A100-PCIE-40GB)",
                 fontsize=11, y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "phase2_formats_poids.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_phase3_quant_maison(quant_q35, quant_q4):
    """Figure 8 : Phase 3 — Quantification maison calibrée SQuAD (Qwen4 + Qwen3.5)."""
    if not quant_q35:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Panneau gauche : F1 sur la config de référence (k=3) pour Qwen4 (A) et Qwen3.5 (B)
    groupes = []
    if all(t in quant_q4 for t in ("llamacpp-qwen4-quant-nocal", "llamacpp-qwen4-quant-unsloth", "llamacpp-qwen4-quant-imat")):
        groupes.append((
            "Qwen4-35B-A3B\n(llama.cpp Q4_K_M)",
            quant_q4["llamacpp-qwen4-quant-nocal"]["f1"],
            quant_q4["llamacpp-qwen4-quant-unsloth"]["f1"],
            quant_q4["llamacpp-qwen4-quant-imat"]["f1"],
        ))
    if all(t in quant_q35 for t in ("q35-maison-rtn-nocal-ref", "q35-maison-preset-ref", "q35-maison-gptq-squad-ref")):
        groupes.append((
            "Qwen3.5-35B-A3B\n(vLLM Marlin W4A16)",
            quant_q35["q35-maison-rtn-nocal-ref"]["f1"],
            quant_q35["q35-maison-preset-ref"]["f1"],
            quant_q35["q35-maison-gptq-squad-ref"]["f1"],
        ))

    if groupes:
        xs1 = list(range(len(groupes)))
        w = 0.25
        v_nocal = [g[1] for g in groupes]
        v_pre = [g[2] for g in groupes]
        v_cal = [g[3] for g in groupes]
        b1 = ax1.bar([x - w for x in xs1], v_nocal, width=w, color="#f59e0b", label="Sans calibration (naïf)")
        b2 = ax1.bar(xs1, v_pre, width=w, color="#64748b", label="Preset (unsloth / Qwen)")
        b3 = ax1.bar([x + w for x in xs1], v_cal, width=w, color="#059669", label="Maison calibré SQuAD train")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax1.set_xticks(xs1)
        ax1.set_xticklabels([g[0] for g in groupes], fontsize=8.8)
        ax1.set_ylabel("Score F1 (%) sur référence k=3")
        ax1.set_title("Qualité SQuAD (F1 sur k=3 · A + B)", fontsize=10.5)
        ax1.set_ylim(58, 84.5)
        ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax1.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Panneau droit : e2e p95 (ms) sur les 4 configs Qwen3.5
    cfgs = [("ref", "ref\n(k=3)"), ("k2", "k2\n(pro-TTFT)"), ("rr5-k1", "rr5-k1\n(mid)"), ("large-rr5-k1", "large-rr5-k1\n(qualité)")]
    xs2 = list(range(len(cfgs)))
    w = 0.25
    p95_pre = [quant_q35[f"q35-maison-preset-{c}"]["e2e_p95_ms"] for c, _ in cfgs]
    p95_rtn = [quant_q35[f"q35-maison-rtn-nocal-{c}"]["e2e_p95_ms"] for c, _ in cfgs]
    p95_gptq = [quant_q35[f"q35-maison-gptq-squad-{c}"]["e2e_p95_ms"] for c, _ in cfgs]

    c1 = ax2.bar([x - w for x in xs2], p95_pre, width=w, color="#64748b", label="Preset officiel Qwen")
    c2 = ax2.bar(xs2, p95_rtn, width=w, color="#f59e0b", label="RTN maison (sans calib.)")
    c3 = ax2.bar([x + w for x in xs2], p95_gptq, width=w, color="#059669", label="GPTQ maison (SQuAD train)")
    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.set_xticks(xs2)
    ax2.set_xticklabels([lbl for _, lbl in cfgs], fontsize=8.3)
    ax2.set_ylabel("Latence bout en bout p95 (ms)")
    ax2.set_title("Latence p95 Qwen3.5 (réponses plus concises)", fontsize=10.5)
    ax2.set_ylim(160, 290)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.suptitle("Phase 3 : quantification INT4 maison calibrée sur SQuAD train (A100)",
                 fontsize=11, y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "phase3_quant_maison.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)



def fig_phase3_lora(quant_q35, ft_q35, quant_q4):
    """Figure 9 : Phase 3 — Fine-tuning LoRA (N=1000) sur Qwen4 et Qwen3.5."""
    if not quant_q35 or not ft_q35:
        return
    groupes = []
    if all(t in quant_q4 for t in ("llamacpp-qwen4-quant-imat", "llamacpp-qwen4-quant-lora-n1000")):
        groupes.append((
            "Qwen4\nref (k=3)\nllama.cpp",
            quant_q4["llamacpp-qwen4-quant-imat"],
            quant_q4["llamacpp-qwen4-quant-lora-n1000"],
        ))
    for cfg, lbl in [
        ("ref", "Qwen3.5\nref (k=3)\nvLLM"),
        ("k2", "Qwen3.5\nk2\n(pro-TTFT)"),
        ("rr5-k1", "Qwen3.5\nrr5-k1\n(mid)"),
        ("large-rr5-k1", "Qwen3.5\nlarge-rr5-k1\n(qualité)"),
    ]:
        tk_b = f"q35-maison-gptq-squad-{cfg}"
        tk_a = f"q35-lora-merged-{cfg}"
        if tk_b in quant_q35 and tk_a in ft_q35:
            groupes.append((lbl, quant_q35[tk_b], ft_q35[tk_a]))

    if not groupes:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    xs = list(range(len(groupes)))
    w = 0.36

    f1_before = [g[1]["f1"] for g in groupes]
    f1_after = [g[2]["f1"] for g in groupes]
    em_after = [g[2]["em"] for g in groupes]
    em_before = [g[1]["em"] for g in groupes]

    b1 = ax1.bar([x - w / 2 for x in xs], f1_before, width=w, color="#94a3b8", label="Avant LoRA (INT4 maison)")
    b2 = ax1.bar([x + w / 2 for x in xs], f1_after, width=w, color="#059669", label="Après LoRA fusionné (N=1000)")
    for i, bar in enumerate(b1):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=7.6, color="#334155", fontweight="bold")
    for i, bar in enumerate(b2):
        h = bar.get_height()
        dem = em_after[i] - em_before[i]
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}\n(EM {em_after[i]:.0f}, +{dem:.0f})",
                 ha="center", va="bottom", fontsize=6.6, color="#065f46", fontweight="bold", linespacing=1.1)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([g[0] for g in groupes], fontsize=8.0)
    ax1.set_ylabel("Score F1 (%)")
    ax1.set_title("Qualité SQuAD (F1 & Exact Match)", fontsize=10.5)
    ax1.set_ylim(62, 92.5)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=7.7, frameon=True)

    p95_before = [g[1]["e2e_p95_ms"] for g in groupes]
    p95_after = [g[2]["e2e_p95_ms"] for g in groupes]

    c1 = ax2.bar([x - w / 2 for x in xs], p95_before, width=w, color="#94a3b8", label="Avant LoRA (INT4 maison)")
    c2 = ax2.bar([x + w / 2 for x in xs], p95_after, width=w, color="#059669", label="Après LoRA fusionné (N=1000)")
    for bars, col in ((c1, "#334155"), (c2, "#065f46")):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 8.0, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=7.6, color=col, fontweight="bold")
    for i, (pb, pa) in enumerate(zip(p95_before, p95_after)):
        ax2.text(i + w / 2, pa / 2, f"{pa - pb:.0f}\nms",
                 ha="center", va="center", fontsize=6.7, color="white", fontweight="bold", linespacing=1.05)

    ax2.set_xticks(xs)
    ax2.set_xticklabels([g[0] for g in groupes], fontsize=8.0)
    ax2.set_ylabel("Latence bout en bout p95 (ms)")
    ax2.set_title("Latence de queue p95 (réponses −25 % à −65 % plus courtes)", fontsize=10.5)
    ax2.set_ylim(0, 620)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=7.7, frameon=True)

    fig.suptitle("Phase 3 : fine-tuning LoRA SQuAD train (N=1000, r=16, alpha=32) — A100 40 Go",
                 fontsize=11, y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "phase3_lora_qwen35.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pipeline = charger_pipeline()
    bench = charger_bench()
    bench_full = charger_bench_complet()
    configs_q35 = charger_jsonl("results/configs_qwen35.jsonl")
    quants_q35 = charger_jsonl("results/quants_qwen35.jsonl")
    quant_q35 = charger_jsonl("results/quant_qwen35.jsonl")
    quant_q4 = charger_jsonl("results/quant_qwen4.jsonl")
    ft_q35 = charger_jsonl("results/finetune_qwen35.jsonl")

    fig_debit_charge(bench)
    fig_ttft_percu(pipeline)
    fig_topk_compromis(pipeline)
    fig_t4_vs_a100(pipeline)
    fig_phase2_pareto(configs_q35)
    fig_phase2_charge(bench_full)
    fig_phase2_formats(quants_q35)
    fig_phase3_quant_maison(quant_q35, quant_q4)
    fig_phase3_lora(quant_q35, ft_q35, quant_q4)

    for fname in sorted(os.listdir(OUT_DIR)):
        if fname.endswith(".png"):
            print("Généré :", os.path.join(OUT_DIR, fname))


if __name__ == "__main__":
    main()
