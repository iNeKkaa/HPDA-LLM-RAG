"""Roofline de l'A100 avec les mesures du profilage (results/profiling/kernels.jsonl).

    python -m rag.roofline

Pour chaque modèle et chaque phase :
  intensité arithmétique = FLOPs / octets de poids lus     (FLOP par octet)
  performance atteinte   = FLOPs / temps GPU mesuré         (TFLOPS)
Affiche le tableau et écrit results/profiling/roofline.png.

Approximations (assumées, ordre de grandeur) :
  - FLOPs = 2 × paramètres actifs × tokens (on néglige l'attention : ~500 tokens de prompt)
  - prefill : chaque poids touché est lu une fois pour tout le prompt ;
    décodage : poids actifs lus une fois par token (le cache KV est petit ici)
  - les mesures viennent de vLLM en --enforce-eager (sans CUDA graphs) : en service normal
    le décodage du MoE est plus rapide (TPOT 6,9 ms au lieu de 12,5 ms).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# A100-PCIE-40GB
PEAK_TFLOPS = 312      # BF16 Tensor Cores (dense)
BANDWIDTH_TBS = 1.555  # HBM2

# Requêtes du profilage (rag/profile_requests.py) : 5 requêtes, 128 tokens générés chacune
N_REQUESTS, PROMPT_TOKENS, DECODE_TOKENS = 5, 500, 128

# Comptés dans les fichiers safetensors (en Go), hors vision, MTP et table d'embeddings
# (une seule ligne lue par token). lm_head n'est calculé que pour le dernier token.
MODELS = {
    "vllm-7b-bf16": {
        "label": "Qwen2.5-7B BF16 (dense)",
        "active_params": 6.53e9,     # 13,05 Go BF16 / 2
        "prefill_bytes": 14.14e9,    # corps + lm_head
        "decode_bytes": 14.14e9,
    },
    "vllm-dense9b-bf16": {
        "label": "Qwen3.5-9B BF16 (dense)",
        "active_params": 6.92e9,
        "prefill_bytes": 15.87e9,
        "decode_bytes": 15.87e9,
    },
    "vllm-moe-int4": {
        "label": "Qwen3.5-35B-A3B INT4 (MoE)",
        # 1,31 G (attention, BF16) + 0,13 G (expert partagé) + 8/256 des 32,2 G des experts
        "active_params": 2.44e9,
        # prefill : ~500 tokens × 8 experts touchent presque les 256 experts de chaque couche
        "prefill_bytes": 2.61e9 + 0.25e9 + 1.02e9 + 16.92e9,
        # décodage : 8 experts sur 256 seulement
        "decode_bytes": 2.61e9 + 0.25e9 + 1.02e9 + 16.92e9 * 8 / 256,
    },
}
COLORS = {"vllm-7b-bf16": "#257de0", "vllm-dense9b-bf16": "#f47230", "vllm-moe-int4": "#00b894"}


def main():
    rows = [json.loads(l) for l in open("results/profiling/kernels.jsonl", encoding="utf-8")]
    points = []
    print(f"{'modèle':28s} {'phase':8s} {'temps':>12s} {'FLOP/o':>7s} {'TFLOPS':>7s} {'% pic':>6s} {'To/s':>6s}")
    for r in rows:
        m = MODELS.get(r["tag"])
        if m is None:
            continue
        if r["phase"] == "prefill":
            tokens, seconds = PROMPT_TOKENS, r["gpu_ms"] / N_REQUESTS / 1000   # par requête
            nbytes, unit = m["prefill_bytes"], f"{1000 * seconds:.1f} ms/req"
        else:
            tokens, seconds = 1, r["gpu_ms"] / (N_REQUESTS * DECODE_TOKENS) / 1000  # par token
            nbytes, unit = m["decode_bytes"], f"{1000 * seconds:.1f} ms/tok"
        flops = 2 * m["active_params"] * tokens
        ai, tflops, tbs = flops / nbytes, flops / seconds / 1e12, nbytes / seconds / 1e12
        points.append((r["tag"], r["phase"], ai, tflops))
        print(f"{m['label']:28s} {r['phase']:8s} {unit:>12s} {ai:7.1f} {tflops:7.1f} "
              f"{100 * tflops / PEAK_TFLOPS:5.1f}% {tbs:6.2f}")

    # Le toit : min(pic de calcul, bande passante × intensité)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = [0.3 * 1.2 ** i for i in range(60)]
    ax.plot(xs, [min(PEAK_TFLOPS, BANDWIDTH_TBS * x) for x in xs], color="#555555", lw=2)
    ridge = PEAK_TFLOPS / BANDWIDTH_TBS
    ax.axvline(ridge, color="#bbbbbb", lw=1, ls="--")
    ax.text(ridge * 1.08, 0.5, f"point d'équilibre\n{ridge:.0f} FLOP/octet", color="#555555", fontsize=8)
    ax.text(0.4, 30, f"limité par la mémoire\n({BANDWIDTH_TBS} To/s)", color="#555555", fontsize=8)
    ax.text(800, PEAK_TFLOPS * 1.12, f"pic BF16 {PEAK_TFLOPS} TFLOPS", color="#555555", fontsize=8, ha="center")

    seen = set()
    for tag, phase, ai, tflops in points:
        label = MODELS[tag]["label"] if tag not in seen else None
        seen.add(tag)
        ax.scatter(ai, tflops, s=70, color=COLORS[tag], marker="o" if phase == "prefill" else "s",
                   edgecolors="white", linewidths=2, zorder=3, label=label)
        # décalage vertical par modèle pour que les étiquettes ne se chevauchent pas
        dy = {"vllm-7b-bf16": 4, "vllm-dense9b-bf16": -10, "vllm-moe-int4": -3}[tag]
        ax.annotate("prefill" if phase == "prefill" else "décodage", (ai, tflops),
                    textcoords="offset points", xytext=(8, dy), fontsize=8, color="#333333")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.3, 3000); ax.set_ylim(0.2, 700)
    ax.set_xlabel("Intensité arithmétique (FLOP par octet de poids lu)")
    ax.set_ylabel("Performance atteinte (TFLOPS)")
    ax.set_title("Roofline A100 : prefill (ronds) et décodage (carrés), vLLM eager", fontsize=10)
    ax.grid(True, which="major", color="#eeeeee"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig("results/profiling/roofline.png", dpi=150)
    print("Figure : results/profiling/roofline.png")


if __name__ == "__main__":
    main()
